#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Find angles and dihedrals that moltemplate silently left out.

moltemplate's "By Type" rules only create an angle or dihedral when some
rule matches its atom types; when the force field has no parameter for a
combination, the term is simply missing from system.data. This module
compares the angles/dihedrals in a LAMMPS data file with those implied by
its bonds and reports the type combinations that were left out.
"""

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

_SECTIONS = ("Masses", "Atoms", "Velocities", "Bonds", "Angles",
             "Dihedrals", "Impropers")

# moltemplate's replace{} names of OPLS-AA/COMPASS-style force fields:
# "55_bCT_aCT_dCT_iCT" is atom type 55 with its bonded classes appended.
_BONDED_SUFFIX = re.compile(
    r"^(.+?)_b([^_\s]*)_a([^_\s]*)_d([^_\s]*)_i([^_\s]*)$")
_CLASS_GROUP = {"bond": 2, "angle": 3, "dihedral": 4, "improper": 5}


def base_name(name: str) -> str:
    """Type name without moltemplate's bonded-class suffix.

    "55_bCT_aCT_dCT_iCT" -> "55"; names without the suffix are returned
    unchanged.
    """
    match = _BONDED_SUFFIX.match(name)
    return match.group(1) if match else name


def bonded_class(name: str, kind: str) -> Optional[str]:
    """
    Bonded class that selects the parameters of one kind of term.

    Args:
        name: moltemplate atom type name, optionally with its path
            ("@/atom:OPLSAA/55_bCT_aCT_dCT_iCT" or "55_bCT_aCT_dCT_iCT").
        kind: "bond", "angle", "dihedral" or "improper".

    Returns:
        The class ("CT"), or None for a name without bonded classes (GAFF,
        DREIDING), whose type name is itself what the rules match.
    """
    match = _BONDED_SUFFIX.match(name.rsplit("/", 1)[-1].split(":")[-1])
    return match.group(_CLASS_GROUP[kind]) if match else None


def type_names(data_path: Path) -> Dict[str, str]:
    """
    {type name without bonded classes: full name} from the Masses comments
    of a data file ("55" -> "55_bCT_aCT_dCT_iCT").
    """
    names: Dict[str, str] = {}
    section = None
    for raw in Path(data_path).read_text().splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if re.match(r"^[A-Za-z]", line):
            section = line.split()[0]
            continue
        if section == "Masses" and "#" in raw:
            full = raw.split("#", 1)[1].strip()
            names[base_name(full)] = full
    return names


def missing_bonded_terms(
    data_path: Path,
    type_names: Optional[Iterable[str]] = None,
) -> Dict[str, Counter]:
    """
    Angles and dihedrals implied by the bonds but absent from a data file.

    Args:
        data_path: LAMMPS data file (atom style full/molecular/angle/bond,
            i.e. atom type in the third column) with type names as comments
            in the Masses section, as moltemplate writes them.
        type_names: Only consider terms whose atoms all have one of these
            type names (e.g. the organic force field's types, to leave out
            an inorganic slab that intentionally has no dihedrals). Names
            are compared without moltemplate's bonded-class suffix
            ("55_bCT_aCT_dCT_iCT" -> "55").

    Returns:
        {"angle": Counter, "dihedral": Counter} of missing terms keyed by
        their atom type names (canonical direction).
    """
    names: Dict[str, str] = {}
    atom_type: Dict[str, str] = {}
    adj: Dict[str, Set[str]] = defaultdict(set)
    present = {"angle": set(), "dihedral": set()}
    section = None
    for raw in Path(data_path).read_text().splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        head = line.split()[0]
        if head in _SECTIONS:
            section = head
            continue
        if re.match(r"^[A-Za-z]", line):
            section = None
            continue
        f = line.split()
        if section == "Masses":
            names[f[0]] = raw.split("#", 1)[1].strip() if "#" in raw else f[0]
        elif section == "Atoms":
            atom_type[f[0]] = f[2]
        elif section == "Bonds":
            adj[f[2]].add(f[3])
            adj[f[3]].add(f[2])
        elif section == "Angles":
            a = tuple(f[2:5])
            present["angle"].add(min(a, a[::-1]))
        elif section == "Dihedrals":
            d = tuple(f[2:6])
            present["dihedral"].add(min(d, d[::-1]))

    allowed = None if type_names is None else set(type_names)

    def type_of(atom: str) -> str:
        t = atom_type.get(atom, "?")
        return base_name(names.get(t, t))

    def considered(atoms: Tuple[str, ...]) -> bool:
        return allowed is None or all(type_of(a) in allowed for a in atoms)

    def key(atoms: Tuple[str, ...]) -> Tuple[str, ...]:
        t = tuple(type_of(a) for a in atoms)
        return min(t, t[::-1])

    missing = {"angle": Counter(), "dihedral": Counter()}
    for j, neighbors in adj.items():
        nb = sorted(neighbors)
        for x in range(len(nb)):
            for y in range(x + 1, len(nb)):
                a = (nb[x], j, nb[y])
                if considered(a) and min(a, a[::-1]) not in present["angle"]:
                    missing["angle"][key(a)] += 1
    for j in adj:
        for k in adj[j]:
            if k < j:
                continue
            for i in adj[j] - {k}:
                for m in adj[k] - {j, i}:
                    d = (i, j, k, m)
                    if considered(d) and min(d, d[::-1]) not in present["dihedral"]:
                        missing["dihedral"][key(d)] += 1
    return missing


def format_missing(missing: Dict[str, Counter], limit: int = 10,
                   full_names: Optional[Dict[str, str]] = None) -> str:
    """
    One line per kind: total count and the most common type combos.

    With ``full_names`` (see type_names), combos of OPLS/COMPASS-style
    types also show the bonded classes a parameter must be given for:
    "57-58-712 [CT-CT-CY] x26".
    """
    def label(kind: str, types: Tuple[str, ...]) -> str:
        text = "-".join(types)
        if full_names:
            classes = [bonded_class(full_names.get(t, t), kind) for t in types]
            if all(classes):
                text += f" [{'-'.join(classes)}]"
        return text

    parts = []
    for kind, counts in missing.items():
        if not counts:
            continue
        top = ", ".join(f"{label(kind, k)} x{n}"
                        for k, n in counts.most_common(limit))
        more = "" if len(counts) <= limit else f", ... ({len(counts)} combinations)"
        total = sum(counts.values())
        parts.append(f"{total} {kind}{'' if total == 1 else 's'} ({top}{more})")
    return "; ".join(parts)
