#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert an AutoPoly cis-PIP LAMMPS project into a GROMACS repeat-unit system.

The input project is the output of a ``nanocomposite_mc`` run that packed
only linear 20-unit cis-PIP chains (each chain has 262 atoms).  Chains are
repeated in GROMACS from the supplied 262-atom ``chain.itp``; the LAMMPS
``system.data`` is only read, never modified or rewritten.

Mapping sources:

* ``moltemplate/input/system.lt`` -- final instance order (including
  per-instance regrown classes ``<class_name>__<instance>``).
* ``build/<ff>/units.json`` -- the actual moltemplate class name of each
  unit.
* ``build/<ff>/poly_N.chain.json`` -- per-monomer variant, element, bond
  graph, and local atom order.
* ``geometry/geometry.json`` -- the geometry map number of each local atom.
* the external 262-atom ``chain.itp`` and ``cispip20_atom_map.csv`` --
  target atom order, roles, names, elements, and bond graph.

The PIP local-role tables below are intentionally frozen.  Do not infer a
mapping from atom names and do not select one by graph isomorphism: any
unexpected role, atom count, element, or bond graph is an error.

Usage::

    python tools/convert_pip_lammps_to_gromacs.py \
        --project <project-dir> \
        --force-field oplsaa \
        --chain-itp <chain.itp> \
        --target-atom-map <cispip20_atom_map.csv> \
        --output-dir <new-output-dir>

Created on 2026-12-03
@author: zwu
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

N_UNITS = 20
ATOMS_PER_CHAIN = 262
ATOMS_PER_UNIT = (14,) + (13,) * (N_UNITS - 2) + (14,)
N_BONDS_PER_CHAIN = ATOMS_PER_CHAIN - 1

#: Frozen cis-PIP local atom roles (local index -> target CSV role).
FIRST_ROLES = (
    "head_methyl_1", "d_CH2", "sp2_C", "head_methyl_2", "sp2_CH",
    "H_head_methyl_1_1", "H_head_methyl_1_2", "H_head_methyl_1_3",
    "H_head_methyl_2_1", "H_head_methyl_2_2", "H_head_methyl_2_3",
    "H_sp2_CH_1", "H_d_CH2_1", "H_d_CH2_2",
)
MIDDLE_ROLES = (
    "a_CH2", "d_CH2", "sp2_C", "m_branch_methyl", "c_sp2_CH",
    "H_a_CH2_1", "H_a_CH2_2", "H_m_branch_methyl_1",
    "H_m_branch_methyl_2", "H_m_branch_methyl_3", "H_c_sp2_CH_1",
    "H_d_CH2_1", "H_d_CH2_2",
)
END_ROLES = (
    "a_CH2", "sp2_C", "m_branch_methyl", "c_sp2_CH", "terminal_methyl",
    "H_a_CH2_1", "H_a_CH2_2", "H_m_branch_methyl_1",
    "H_m_branch_methyl_2", "H_m_branch_methyl_3", "H_c_sp2_CH_1",
    "H_terminal_methyl_1", "H_terminal_methyl_2", "H_terminal_methyl_3",
)

REQUIRED_CSV_COLUMNS = (
    "target_atom_index", "target_atom_name", "target_unit_index", "role",
    "element",
)
ATOM_MAP_COLUMNS = (
    "gromacs_atom_index", "mol_id", "chain_instance", "unit_id",
    "target_atom_index", "target_atom_name", "target_unit_index", "role",
    "data_atom_id", "monomer_index", "variant", "local_atom_index",
    "geometry_map_num", "element", "lammps_atom_type",
)

_INSTANCE_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*new\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)(?=\s|\.|$)"
)
_NEW_RE = re.compile(r"^\s*\S+\s*=\s*new\b")
_INT_RE = re.compile(r"^[+-]?\d+$")


class ConversionError(Exception):
    """Raised when the input does not satisfy the frozen conversion contract."""


def _fail(message: str) -> None:
    raise ConversionError(message)


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        _fail(f"{label} not found: {path}")
    return path


def _load_json(path: Path, label: str) -> dict:
    _require_file(path, label)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        _fail(f"invalid JSON in {label} {path}: {exc}")
    if not isinstance(data, dict):
        _fail(f"{label} {path} must contain a JSON object")
    return data


def _as_int(value: object, what: str) -> int:
    text = str(value).strip()
    if not _INT_RE.match(text):
        _fail(f"{what} must be an integer, got {value!r}")
    return int(text)


def _as_float(value: object, what: str) -> float:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        _fail(f"{what} must be a number, got {value!r}")
    if not math.isfinite(number):
        _fail(f"{what} must be finite, got {value!r}")
    return number


def _roles_for_unit(unit_index: int) -> Tuple[str, ...]:
    if unit_index == 1:
        return FIRST_ROLES
    if unit_index == N_UNITS:
        return END_ROLES
    return MIDDLE_ROLES


def _parse_system_lt(path: Path) -> List[Tuple[str, str]]:
    """Return (instance, class token) pairs in system.lt emission order."""
    _require_file(path, "system.lt")
    instances: List[Tuple[str, str]] = []
    seen = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(),
                                  start=1):
        line = raw.split("#", 1)[0].strip()
        if not line or not _NEW_RE.match(line):
            continue
        match = _INSTANCE_RE.match(line)
        if match is None:
            _fail(
                f"cannot parse moltemplate instance on line {lineno} of "
                f"{path}: {raw.strip()!r}"
            )
        instance, class_name = match.groups()
        if instance in seen:
            _fail(f"duplicate moltemplate instance name '{instance}' in {path}")
        seen.add(instance)
        instances.append((instance, class_name))
    if not instances:
        _fail(f"no moltemplate instances found in {path}")
    return instances


def _validate_units(units: dict, force_field: str) -> List[dict]:
    if str(units.get("force_field")) != force_field:
        _fail(
            f"units.json force_field is {units.get('force_field')!r}, "
            f"expected {force_field!r}"
        )
    unit_list = units.get("units")
    if not isinstance(unit_list, list) or not unit_list:
        _fail("units.json contains no units")
    for unit in unit_list:
        if not isinstance(unit, dict):
            _fail("units.json contains a non-object unit entry")
        unit_id = str(unit.get("id"))
        kind = unit.get("kind")
        if kind != "polymer":
            _fail(
                f"unit '{unit_id}' has kind {kind!r}; this converter handles "
                "pure linear polymers only (molecules, inorganics, fillers, "
                "and substrates are not supported)"
            )
        role = unit.get("role", "film")
        if role != "film":
            _fail(
                f"unit '{unit_id}' has role {role!r}; this converter handles "
                "film polymers only (substrate/filler/graft roles are not "
                "supported)"
            )
        if unit.get("topology") != "linear":
            _fail(
                f"unit '{unit_id}' has topology {unit.get('topology')!r}; "
                "only linear chains are supported"
            )
        if unit.get("n_monomers") != N_UNITS:
            _fail(
                f"unit '{unit_id}' has n_monomers={unit.get('n_monomers')}; "
                f"this converter requires {N_UNITS} units per chain"
            )
        if not unit.get("lt_file"):
            _fail(f"unit '{unit_id}' has no lt_file")
        if not unit.get("chain_file"):
            _fail(f"unit '{unit_id}' has no chain_file")
    return unit_list


def _class_name(unit: dict) -> str:
    lt_file = unit.get("lt_file")
    if not isinstance(lt_file, str) or not lt_file.strip():
        _fail(f"unit '{unit.get('id')}' has no usable lt_file")
    return str(unit.get("lt_class") or Path(lt_file).stem)


def _resolve_instances(instances: List[Tuple[str, str]], units: List[dict],
                       build_dir: Path) -> List[dict]:
    by_class: Dict[str, dict] = {}
    for unit in units:
        name = _class_name(unit)
        if name in by_class:
            _fail(f"duplicate moltemplate class name '{name}' in units.json")
        by_class[name] = unit

    resolved: List[dict] = []
    used = set()
    for instance, class_name in instances:
        unit = None
        if class_name in by_class:
            unit = by_class[class_name]
        elif "__" in class_name:
            base, suffix = class_name.split("__", 1)
            unit = by_class.get(base)
            if unit is None:
                _fail(
                    f"cannot resolve instance '{instance}' class "
                    f"'{class_name}': base class '{base}' is not in units.json"
                )
            if suffix != instance:
                _fail(
                    f"regrown class '{class_name}' does not match instance "
                    f"'{instance}' (expected '{base}__{instance}')"
                )
        if unit is None:
            _fail(
                f"cannot resolve instance '{instance}' class '{class_name}' "
                "to a polymer unit in units.json"
            )
        chain_file = build_dir / str(unit["chain_file"])
        _require_file(chain_file, f"chain file for unit '{unit['id']}'")
        resolved.append({
            "instance": instance,
            "class_name": class_name,
            "unit": unit,
            "chain_file": chain_file,
        })
        used.add(str(unit["id"]))

    unused = [str(u["id"]) for u in units if str(u["id"]) not in used]
    if unused:
        _fail(
            f"units.json unit(s) {unused} are not instantiated in system.lt; "
            "the data file and instance order would be ambiguous"
        )
    return resolved


def _parse_target_map(path: Path) -> Tuple[Dict[int, dict], Dict[Tuple[int, str], dict]]:
    _require_file(path, "target atom map")
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in fields]
        if missing:
            _fail(f"target atom map {path} lacks column(s) {missing}")
        rows = list(reader)
    if len(rows) != ATOMS_PER_CHAIN:
        _fail(
            f"target atom map has {len(rows)} rows, expected exactly "
            f"{ATOMS_PER_CHAIN}"
        )

    by_index: Dict[int, dict] = {}
    by_unit_role: Dict[Tuple[int, str], dict] = {}
    per_unit: Dict[int, List[dict]] = {}
    for lineno, raw in enumerate(rows, start=2):
        row = {
            "target_atom_index": _as_int(
                raw.get("target_atom_index"),
                f"target_atom_index on line {lineno}"),
            "target_atom_name": str(raw.get("target_atom_name", "")).strip(),
            "target_unit_index": _as_int(
                raw.get("target_unit_index"),
                f"target_unit_index on line {lineno}"),
            "role": str(raw.get("role", "")).strip(),
            "element": str(raw.get("element", "")).strip(),
        }
        if not row["target_atom_name"]:
            _fail(f"empty target_atom_name on line {lineno} of {path}")
        if not row["role"]:
            _fail(f"empty role on line {lineno} of {path}")
        if not row["element"]:
            _fail(f"empty element on line {lineno} of {path}")
        index = row["target_atom_index"]
        unit_index = row["target_unit_index"]
        if index in by_index:
            _fail(f"duplicate target_atom_index {index} in {path}")
        if not 1 <= unit_index <= N_UNITS:
            _fail(
                f"target_unit_index {unit_index} on line {lineno} of {path} "
                f"is outside 1..{N_UNITS}"
            )
        key = (unit_index, row["role"])
        if key in by_unit_role:
            _fail(
                f"duplicate role '{row['role']}' for target unit "
                f"{unit_index} in {path}"
            )
        by_index[index] = row
        by_unit_role[key] = row
        per_unit.setdefault(unit_index, []).append(row)

    if set(by_index) != set(range(1, ATOMS_PER_CHAIN + 1)):
        _fail(
            f"target atom map indices are not exactly 1..{ATOMS_PER_CHAIN}"
        )
    if set(per_unit) != set(range(1, N_UNITS + 1)):
        _fail(f"target atom map does not cover target units 1..{N_UNITS}")
    for unit_index in range(1, N_UNITS + 1):
        expected = _roles_for_unit(unit_index)
        rows = per_unit[unit_index]
        if len(rows) != ATOMS_PER_UNIT[unit_index - 1]:
            _fail(
                f"target unit {unit_index} has {len(rows)} atoms, expected "
                f"{ATOMS_PER_UNIT[unit_index - 1]}"
            )
        actual_roles = {row["role"] for row in rows}
        if actual_roles != set(expected):
            missing_roles = sorted(set(expected) - actual_roles)
            extra_roles = sorted(actual_roles - set(expected))
            _fail(
                f"target unit {unit_index} role set is incomplete or "
                f"unexpected (missing {missing_roles}, extra {extra_roles})"
            )
    return by_index, by_unit_role


def _parse_chain_itp(path: Path) -> dict:
    _require_file(path, "chain.itp")
    atoms: List[dict] = []
    bonds: List[Tuple[int, int]] = []
    moleculetype: Optional[str] = None
    section: Optional[str] = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[] ").lower()
            continue
        if section == "moleculetype":
            if moleculetype is None:
                moleculetype = line.split()[0]
        elif section == "atoms":
            fields = line.split()
            if len(fields) < 6:
                _fail(f"malformed [ atoms ] line in {path}: {raw.strip()!r}")
            atoms.append({
                "index": _as_int(fields[0], "[ atoms ] index"),
                "residue": _as_int(fields[2], "[ atoms ] residue"),
                "resname": fields[3],
                "name": fields[4],
            })
        elif section == "bonds":
            fields = line.split()
            if len(fields) < 2:
                _fail(f"malformed [ bonds ] line in {path}: {raw.strip()!r}")
            bonds.append((
                _as_int(fields[0], "[ bonds ] atom index"),
                _as_int(fields[1], "[ bonds ] atom index"),
            ))

    if moleculetype is None:
        _fail(f"{path} has no [ moleculetype ] section")
    if moleculetype != "chain":
        _fail(
            f"{path} moleculetype is '{moleculetype}', expected 'chain' "
            "(system.top writes '[ molecules ] chain N')"
        )
    if len(atoms) != ATOMS_PER_CHAIN:
        _fail(f"{path} [ atoms ] has {len(atoms)} rows, expected {ATOMS_PER_CHAIN}")
    for position, atom in enumerate(atoms, start=1):
        if atom["index"] != position:
            _fail(
                f"{path} [ atoms ] index {atom['index']} does not match its "
                f"row number {position}"
            )
        if not 1 <= atom["residue"] <= 99999:
            _fail(f"{path} [ atoms ] residue {atom['residue']} is out of range")
        if not atom["resname"] or len(atom["resname"]) > 5:
            _fail(f"{path} [ atoms ] resname {atom['resname']!r} does not fit .gro")
        if not atom["name"] or len(atom["name"]) > 5:
            _fail(f"{path} [ atoms ] atom name {atom['name']!r} does not fit .gro")

    normalized = [tuple(sorted(pair)) for pair in bonds]
    if len(bonds) != N_BONDS_PER_CHAIN:
        _fail(
            f"{path} [ bonds ] has {len(bonds)} rows, expected "
            f"{N_BONDS_PER_CHAIN}"
        )
    if len(set(normalized)) != N_BONDS_PER_CHAIN:
        _fail(f"{path} [ bonds ] contains duplicate bonds")
    for a, b in bonds:
        if not (1 <= a <= ATOMS_PER_CHAIN and 1 <= b <= ATOMS_PER_CHAIN):
            _fail(f"{path} [ bonds ] endpoint out of range: {a} {b}")
    return {
        "atoms": atoms,
        "bonds": set(normalized),
        "moleculetype": moleculetype,
    }


def _parse_lammps_data(path: Path) -> dict:
    _require_file(path, "system.data")
    lines = path.read_text(encoding="utf-8").splitlines()

    bounds: Dict[str, Tuple[float, float]] = {}
    for raw in lines:
        tokens = raw.split("#", 1)[0].split()
        if any(token in ("xy", "xz", "yz") for token in tokens):
            _fail(
                f"{path} has a triclinic tilt entry; only orthogonal boxes "
                "are supported"
            )
        for axis in ("x", "y", "z"):
            if len(tokens) == 4 and tokens[2:] == [f"{axis}lo", f"{axis}hi"]:
                bounds[axis] = (
                    _as_float(tokens[0], f"{axis}lo"),
                    _as_float(tokens[1], f"{axis}hi"),
                )
    if set(bounds) != {"x", "y", "z"}:
        _fail(f"{path} does not define orthogonal xlo/xhi, ylo/yhi, zlo/zhi")
    lengths = []
    for axis in ("x", "y", "z"):
        lo, hi = bounds[axis]
        if not hi > lo:
            _fail(f"{path} has non-positive {axis} box length ({lo}, {hi})")
        lengths.append(hi - lo)

    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line[0].isalpha():
            current = line.split()[0].lower()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)

    atom_lines = sections.get("atoms")
    if not atom_lines:
        _fail(f"{path} has no Atoms section")
    bond_lines = sections.get("bonds")
    if bond_lines is None:
        _fail(f"{path} has no Bonds section")

    atoms: Dict[int, dict] = {}
    for lineno, line in enumerate(atom_lines, start=1):
        fields = line.split()
        if len(fields) < 7:
            _fail(
                f"{path} Atoms row {lineno} has {len(fields)} columns; "
                "atom_style full (7 columns) is required"
            )
        atom_id = _as_int(fields[0], f"Atoms atom id on row {lineno}")
        mol_id = _as_int(fields[1], f"Atoms mol id on row {lineno}")
        atom_type = _as_int(fields[2], f"Atoms atom type on row {lineno}")
        if atom_id in atoms:
            _fail(f"{path} contains duplicate atom id {atom_id}")
        if mol_id < 1:
            _fail(f"{path} atom {atom_id} has invalid mol id {mol_id}")
        if atom_type < 1:
            _fail(f"{path} atom {atom_id} has invalid atom type {atom_type}")
        _as_float(fields[3], f"Atoms charge of atom {atom_id}")
        atoms[atom_id] = {
            "mol_id": mol_id,
            "atom_type": atom_type,
            "x": _as_float(fields[4], f"Atoms x of atom {atom_id}"),
            "y": _as_float(fields[5], f"Atoms y of atom {atom_id}"),
            "z": _as_float(fields[6], f"Atoms z of atom {atom_id}"),
        }

    bonds: List[Tuple[int, int]] = []
    for lineno, line in enumerate(bond_lines, start=1):
        fields = line.split()
        if len(fields) < 4:
            _fail(f"{path} Bonds row {lineno} is malformed: {line!r}")
        atom_a = _as_int(fields[2], f"Bonds atom id on row {lineno}")
        atom_b = _as_int(fields[3], f"Bonds atom id on row {lineno}")
        if atom_a not in atoms or atom_b not in atoms:
            _fail(
                f"{path} bond {atom_a}-{atom_b} references an atom that is "
                "not in Atoms"
            )
        bonds.append((atom_a, atom_b))

    return {
        "atoms": atoms,
        "bonds": bonds,
        "bounds": bounds,
        "lengths": lengths,
    }


def _load_chain_mapping(resolved: dict, geometry_variants: dict,
                        target_by_unit_role: Dict[Tuple[int, str], dict]
                        ) -> dict:
    chain = _load_json(resolved["chain_file"],
                       f"chain file for '{resolved['instance']}'")
    if chain.get("topology") != "linear":
        _fail(
            f"chain file {resolved['chain_file']} topology is "
            f"{chain.get('topology')!r}; only linear chains are supported"
        )
    monomers = chain.get("monomers")
    templates = chain.get("templates")
    if not isinstance(monomers, list) or len(monomers) != N_UNITS:
        _fail(
            f"chain file {resolved['chain_file']} has "
            f"{len(monomers) if isinstance(monomers, list) else 'no'} "
            f"monomers, expected {N_UNITS}"
        )
    if not isinstance(templates, dict):
        _fail(f"chain file {resolved['chain_file']} has no templates")

    records: List[dict] = []
    target_seen: Dict[int, int] = {}
    offset = 0
    for unit_index, variant in enumerate(monomers, start=1):
        template = templates.get(variant)
        if not isinstance(template, dict):
            _fail(
                f"chain file {resolved['chain_file']} references variant "
                f"'{variant}' with no template"
            )
        expected_atoms = ATOMS_PER_UNIT[unit_index - 1]
        elements = template.get("elements")
        coords = template.get("coords")
        if not isinstance(elements, list) or len(elements) != expected_atoms:
            _fail(
                f"variant '{variant}' has "
                f"{len(elements) if isinstance(elements, list) else 'no'} "
                f"elements, expected {expected_atoms}"
            )
        if not isinstance(coords, list) or len(coords) != expected_atoms:
            _fail(
                f"variant '{variant}' has no {expected_atoms}-atom coordinate "
                "list in the chain file"
            )
        geometry_variant = geometry_variants.get(variant)
        if not isinstance(geometry_variant, dict):
            _fail(f"geometry.json has no variant '{variant}'")
        geometry_atoms = geometry_variant.get("atoms")
        if not isinstance(geometry_atoms, list) or \
                len(geometry_atoms) != expected_atoms:
            _fail(
                f"geometry variant '{variant}' has no {expected_atoms}-atom "
                "atom list"
            )

        roles = _roles_for_unit(unit_index)
        if len(roles) != expected_atoms:
            _fail(
                f"internal role table for target unit {unit_index} has "
                f"{len(roles)} entries, expected {expected_atoms}"
            )
        for local_index, role in enumerate(roles):
            element = str(elements[local_index])
            target = target_by_unit_role.get((unit_index, role))
            if target is None:
                _fail(
                    f"target atom map has no role '{role}' for target unit "
                    f"{unit_index}"
                )
            target_index = target["target_atom_index"]
            if str(target["element"]).strip() != element:
                _fail(
                    f"element mismatch for chain '{resolved['instance']}' "
                    f"unit {unit_index} role '{role}': chain template has "
                    f"{element!r}, target map has {target['element']!r}"
                )
            if target_index in target_seen:
                _fail(
                    f"target atom {target_index} is claimed by two local "
                    f"atoms of chain '{resolved['instance']}'"
                )
            target_seen[target_index] = local_index

            geometry_atom = geometry_atoms[local_index]
            if str(geometry_atom.get("element")) != element:
                _fail(
                    f"geometry variant '{variant}' element {local_index} is "
                    f"{geometry_atom.get('element')!r}, chain template has "
                    f"{element!r}"
                )
            geometry_coords = geometry_atom.get("coords")
            template_coords = coords[local_index]
            if not isinstance(geometry_coords, list) or \
                    len(geometry_coords) != 3 or \
                    not isinstance(template_coords, list) or \
                    len(template_coords) != 3:
                _fail(
                    f"geometry variant '{variant}' atom {local_index} has "
                    "malformed coordinates"
                )
            try:
                coordinate_pairs = [
                    (float(a), float(b))
                    for a, b in zip(geometry_coords, template_coords)
                ]
            except (TypeError, ValueError):
                _fail(
                    f"geometry variant '{variant}' atom {local_index} has "
                    "non-numeric coordinates"
                )
            for a, b in coordinate_pairs:
                if not (math.isfinite(a) and math.isfinite(b)):
                    _fail(
                        f"geometry variant '{variant}' atom {local_index} "
                        "has non-finite coordinates"
                    )
                if abs(a - b) > 1e-6 * max(1.0, abs(a), abs(b)):
                    _fail(
                        f"geometry variant '{variant}' atom {local_index} "
                        "coordinates do not match the chain template"
                    )
            map_num = geometry_atom.get("map_num")
            if not _INT_RE.match(str(map_num).strip()):
                _fail(
                    f"geometry variant '{variant}' atom {local_index} has no "
                    "integer map_num"
                )
            records.append({
                "target_atom_index": target_index,
                "target_atom_name": target["target_atom_name"],
                "target_unit_index": unit_index,
                "role": role,
                "monomer_index": unit_index - 1,
                "variant": variant,
                "local_atom_index": local_index,
                "geometry_map_num": int(str(map_num).strip()),
                "element": element,
                "source_local_index": offset + local_index,
            })
        offset += expected_atoms

    if offset != ATOMS_PER_CHAIN:
        _fail(
            f"chain file {resolved['chain_file']} totals {offset} atoms, "
            f"expected {ATOMS_PER_CHAIN}"
        )
    if set(target_seen) != set(range(1, ATOMS_PER_CHAIN + 1)):
        _fail(
            f"chain '{resolved['instance']}' does not cover all "
            f"{ATOMS_PER_CHAIN} target atoms"
        )
    return {"records": records}


def _assign_data(resolved_chains: List[dict], data: dict, itp: dict) -> None:
    groups: Dict[int, List[int]] = {}
    for atom_id, atom in data["atoms"].items():
        groups.setdefault(atom["mol_id"], []).append(atom_id)
    mol_ids = sorted(groups)
    if len(mol_ids) != len(resolved_chains):
        _fail(
            f"system.data has {len(mol_ids)} molecule groups, but system.lt "
            f"has {len(resolved_chains)} polymer instances"
        )
    appearance: List[int] = []
    for atom_id in sorted(data["atoms"]):
        mol_id = data["atoms"][atom_id]["mol_id"]
        if not appearance or appearance[-1] != mol_id:
            appearance.append(mol_id)
    if appearance != mol_ids:
        _fail(
            "system.data molecule groups are not emitted as contiguous "
            f"ascending blocks (found order {appearance}); the "
            "system.lt-to-data instance order would be ambiguous"
        )
    expected_atoms = len(resolved_chains) * ATOMS_PER_CHAIN
    if len(data["atoms"]) != expected_atoms:
        _fail(
            f"system.data has {len(data['atoms'])} atoms, expected "
            f"{len(resolved_chains)} x {ATOMS_PER_CHAIN} = {expected_atoms}"
        )

    bonds_by_mol: Dict[int, List[Tuple[int, int]]] = {}
    for atom_a, atom_b in data["bonds"]:
        mol_a = data["atoms"][atom_a]["mol_id"]
        mol_b = data["atoms"][atom_b]["mol_id"]
        if mol_a != mol_b:
            _fail(
                f"system.data bond {atom_a}-{atom_b} crosses molecule groups "
                f"{mol_a} and {mol_b}; inter-chain bonds are not supported"
            )
        bonds_by_mol.setdefault(mol_a, []).append((atom_a, atom_b))

    for ordinal, (resolved, mol_id) in enumerate(
            zip(resolved_chains, mol_ids)):
        sorted_atom_ids = sorted(groups[mol_id])
        if len(sorted_atom_ids) != ATOMS_PER_CHAIN:
            _fail(
                f"system.data molecule {mol_id} has {len(sorted_atom_ids)} "
                f"atoms, expected {ATOMS_PER_CHAIN}"
            )
        source_atoms = {index: atom_id for index, atom_id in
                        enumerate(sorted_atom_ids)}
        target_to_atom: Dict[int, int] = {}
        for record in resolved["mapping"]["records"]:
            local_index = record["source_local_index"]
            target_index = record["target_atom_index"]
            if target_index in target_to_atom:
                _fail(
                    f"chain '{resolved['instance']}' maps two data atoms to "
                    f"target atom {target_index}"
                )
            target_to_atom[target_index] = source_atoms[local_index]
        if set(target_to_atom) != set(range(1, ATOMS_PER_CHAIN + 1)):
            _fail(
                f"chain '{resolved['instance']}' does not map every target "
                "atom exactly once"
            )

        chain_bonds = bonds_by_mol.get(mol_id, [])
        if len(chain_bonds) != N_BONDS_PER_CHAIN:
            _fail(
                f"system.data molecule {mol_id} has {len(chain_bonds)} bonds, "
                f"expected {N_BONDS_PER_CHAIN}"
            )
        source_to_local = {atom_id: index for index, atom_id in
                           source_atoms.items()}
        mapped_bonds = []
        for atom_a, atom_b in chain_bonds:
            target_a = resolved["mapping"]["records"][
                source_to_local[atom_a]]["target_atom_index"]
            target_b = resolved["mapping"]["records"][
                source_to_local[atom_b]]["target_atom_index"]
            mapped_bonds.append(tuple(sorted((target_a, target_b))))
        mapped_set = set(mapped_bonds)
        if len(mapped_set) != N_BONDS_PER_CHAIN:
            _fail(
                f"chain '{resolved['instance']}' data bonds collapse to "
                f"{len(mapped_set)} unique target bonds, expected "
                f"{N_BONDS_PER_CHAIN}"
            )
        if mapped_set != itp["bonds"]:
            missing = sorted(itp["bonds"] - mapped_set)[:5]
            extra = sorted(mapped_set - itp["bonds"])[:5]
            _fail(
                f"chain '{resolved['instance']}' data bond graph does not "
                f"match chain.itp [ bonds ] (missing {missing}, extra "
                f"{extra}); refusing to write a GROMACS topology"
            )
        resolved.update({
            "ordinal": ordinal,
            "mol_id": mol_id,
            "data_atom_ids": sorted_atom_ids,
            "target_to_atom": target_to_atom,
            "source_to_local": source_to_local,
        })


def _format_gro(data: dict, resolved_chains: List[dict], itp: dict) -> str:
    xlo, _ = data["bounds"]["x"]
    ylo, _ = data["bounds"]["y"]
    zlo, _ = data["bounds"]["z"]
    n_atoms = len(resolved_chains) * ATOMS_PER_CHAIN
    lines = [f"AutoPoly cis-PIP melt ({len(resolved_chains)} chains)",
             f"{n_atoms:5d}"]
    for resolved in resolved_chains:
        chain_offset = resolved["ordinal"] * ATOMS_PER_CHAIN
        for target_index in range(1, ATOMS_PER_CHAIN + 1):
            atom_id = resolved["target_to_atom"][target_index]
            atom = data["atoms"][atom_id]
            itp_atom = itp["atoms"][target_index - 1]
            x = (atom["x"] - xlo) / 10.0
            y = (atom["y"] - ylo) / 10.0
            z = (atom["z"] - zlo) / 10.0
            lines.append(
                f"{itp_atom['residue']:5d}{itp_atom['resname']:<5s}"
                f"{itp_atom['name']:>5s}{chain_offset + target_index:5d}"
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
            )
    lengths_nm = [value / 10.0 for value in data["lengths"]]
    lines.append(f"{lengths_nm[0]:10.5f}{lengths_nm[1]:10.5f}"
                 f"{lengths_nm[2]:10.5f}")
    return "\n".join(lines) + "\n"


def _format_top(chain_itp: Path, n_chains: int) -> str:
    # Reuse the GAFF/RESP2 chain topology's existing combination rules.
    return (
        "; Reuse the existing GAFF/RESP2 chain topology combination rules.\n"
        "[ defaults ]\n"
        "; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ\n"
        "     1         2          yes        0.5      0.8333\n"
        "\n"
        f'#include "{chain_itp.resolve()}"\n'
        "\n"
        "[ system ]\n"
        "cis-PIP polymer melt\n"
        "\n"
        "[ molecules ]\n"
        f"chain {n_chains}\n"
    )


def _format_atom_map_csv(resolved_chains: List[dict], data: dict) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(ATOM_MAP_COLUMNS)
    for resolved in resolved_chains:
        records = {record["target_atom_index"]: record
                   for record in resolved["mapping"]["records"]}
        for target_index in range(1, ATOMS_PER_CHAIN + 1):
            record = records[target_index]
            atom_id = resolved["target_to_atom"][target_index]
            writer.writerow([
                resolved["ordinal"] * ATOMS_PER_CHAIN + target_index,
                resolved["mol_id"],
                resolved["instance"],
                resolved["unit"]["id"],
                target_index,
                record["target_atom_name"],
                record["target_unit_index"],
                record["role"],
                atom_id,
                record["monomer_index"],
                record["variant"],
                record["local_atom_index"],
                record["geometry_map_num"],
                record["element"],
                data["atoms"][atom_id]["atom_type"],
            ])
    return buffer.getvalue()


def convert(project: Path, force_field: str, chain_itp: Path,
            target_atom_map: Path, output_dir: Path) -> dict:
    """
    Convert one AutoPoly pure cis-PIP project into GROMACS input files.

    All inputs are validated in memory before any output file is written.

    Returns:
        Summary dict with ``n_chains``, ``n_atoms``, ``box_nm``, and paths.
    """
    project = Path(project)
    chain_itp = Path(chain_itp)
    target_atom_map = Path(target_atom_map)
    output_dir = Path(output_dir)
    if not project.is_dir():
        _fail(f"project directory not found: {project}")
    build_dir = project / "build" / force_field
    units_path = build_dir / "units.json"
    system_lt = project / "moltemplate" / "input" / "system.lt"
    geometry_path = project / "geometry" / "geometry.json"
    data_path = project / "system.data"

    outputs = [
        output_dir / "system.gro",
        output_dir / "system.top",
        output_dir / "atom_map.csv",
    ]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        _fail(
            "refusing to overwrite existing output file(s): "
            + ", ".join(existing)
        )
    if output_dir.exists() and not output_dir.is_dir():
        _fail(f"output path exists and is not a directory: {output_dir}")

    units_data = _load_json(units_path, "units.json")
    units = _validate_units(units_data, force_field)
    instances = _parse_system_lt(system_lt)
    resolved_chains = _resolve_instances(instances, units, build_dir)

    target_by_index, target_by_unit_role = _parse_target_map(target_atom_map)
    itp = _parse_chain_itp(chain_itp)
    for index in range(1, ATOMS_PER_CHAIN + 1):
        csv_row = target_by_index[index]
        itp_atom = itp["atoms"][index - 1]
        if itp_atom["name"] != csv_row["target_atom_name"]:
            _fail(
                f"chain.itp atom {index} name {itp_atom['name']!r} differs "
                f"from target map name {csv_row['target_atom_name']!r}"
            )

    data = _parse_lammps_data(data_path)
    geometry = _load_json(geometry_path, "geometry.json")
    geometry_variants = geometry.get("variants")
    if not isinstance(geometry_variants, dict):
        _fail(f"{geometry_path} has no variants object")

    for resolved in resolved_chains:
        resolved["mapping"] = _load_chain_mapping(
            resolved, geometry_variants, target_by_unit_role
        )
    _assign_data(resolved_chains, data, itp)

    gro_text = _format_gro(data, resolved_chains, itp)
    top_text = _format_top(chain_itp, len(resolved_chains))
    csv_text = _format_atom_map_csv(resolved_chains, data)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs[0].write_text(gro_text, encoding="utf-8")
    outputs[1].write_text(top_text, encoding="utf-8")
    outputs[2].write_text(csv_text, encoding="utf-8")

    return {
        "n_chains": len(resolved_chains),
        "n_atoms": len(data["atoms"]),
        "box_nm": tuple(value / 10.0 for value in data["lengths"]),
        "outputs": [str(path) for path in outputs],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a pure linear cis-PIP AutoPoly LAMMPS project into "
            "GROMACS system.gro/system.top by repeating a 262-atom chain.itp."
        )
    )
    parser.add_argument("--project", required=True, type=Path,
                        help="AutoPoly project directory (contains system.data)")
    parser.add_argument("--force-field", default="oplsaa", type=str,
                        help="force-field build directory (default: oplsaa)")
    parser.add_argument("--chain-itp", required=True, type=Path,
                        help="262-atom GROMACS chain.itp")
    parser.add_argument("--target-atom-map", required=True, type=Path,
                        help="cispip20_atom_map.csv")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="new output directory (existing files are refused)")
    args = parser.parse_args(argv)

    try:
        summary = convert(
            project=args.project,
            force_field=args.force_field,
            chain_itp=args.chain_itp,
            target_atom_map=args.target_atom_map,
            output_dir=args.output_dir,
        )
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    box = summary["box_nm"]
    print(f"Converted {summary['n_chains']} chain(s), "
          f"{summary['n_atoms']} atom(s)")
    print(f"Box: {box[0]:.5f} x {box[1]:.5f} x {box[2]:.5f} nm")
    for path in summary["outputs"]:
        print(f"Wrote: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
