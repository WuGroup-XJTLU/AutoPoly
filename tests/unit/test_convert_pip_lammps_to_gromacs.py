#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for tools/convert_pip_lammps_to_gromacs.py.

The real cis-PIP sample test is skipped when its machine-local inputs are
absent.  A synthetic 20-unit fixture exercises the same CLI without any
machine-local files, including a deliberate bond-topology mismatch and an
overwrite refusal.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "convert_pip_lammps_to_gromacs.py"

SAMPLE_PROJECT = Path("/tmp/case_pip20_b80/p")
SAMPLE_CHAIN_ITP = Path(
    "/home/jrf/simulation/NN_MLP_transibility_research/calculations/"
    "cispip_aa_md_20261110/smoke_gmxauto_automem/chain.itp"
)
SAMPLE_ATOM_MAP = Path(
    "/home/jrf/simulation/NN_MLP_transibility_research/calculations/"
    "cispip_h5_resp2/cispip20_atom_map.csv"
)

N_UNITS = 20
ATOMS_PER_CHAIN = 262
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
DEFAULTS_BLOCK = (
    "; Reuse the existing GAFF/RESP2 chain topology combination rules.\n"
    "[ defaults ]\n"
    "; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ\n"
    "     1         2          yes        0.5      0.8333\n"
    "\n"
)


def _roles(unit_index):
    if unit_index == 1:
        return FIRST_ROLES
    if unit_index == N_UNITS:
        return END_ROLES
    return MIDDLE_ROLES


def _run_tool(project, output_dir, chain_itp, atom_map):
    return subprocess.run(
        [
            sys.executable, str(TOOL),
            "--project", str(project),
            "--force-field", "oplsaa",
            "--chain-itp", str(chain_itp),
            "--target-atom-map", str(atom_map),
            "--output-dir", str(output_dir),
        ],
        capture_output=True,
        text=True,
    )


def _read_section(path, name):
    lines = Path(path).read_text().splitlines()
    current = None
    out = []
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line[0].isalpha():
            current = line.split()[0].lower()
            continue
        if current == name.lower():
            out.append(line)
    return out


def _parse_data_atoms(path):
    atoms = {}
    for line in _read_section(path, "Atoms"):
        fields = line.split()
        atoms[int(fields[0])] = {
            "mol_id": int(fields[1]),
            "atom_type": int(fields[2]),
            "coords": tuple(float(v) for v in fields[4:7]),
        }
    return atoms


def _parse_data_bonds(path):
    return [(int(f[2]), int(f[3]))
            for f in (line.split() for line in _read_section(path, "Bonds"))]


def _parse_itp_bonds(path):
    bonds = []
    section = None
    for raw in Path(path).read_text().splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[] ").lower()
            continue
        if section == "bonds":
            fields = line.split()
            bonds.append(tuple(sorted((int(fields[0]), int(fields[1])))))
    return set(bonds)


def _read_atom_map(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _assert_gro_and_permutation(project, output_dir, atom_map_path,
                                chain_itp):
    data_atoms = _parse_data_atoms(project / "system.data")
    atom_rows = _read_atom_map(output_dir / "atom_map.csv")
    lines = (output_dir / "system.gro").read_text().splitlines()
    n_atoms = len(data_atoms)
    assert int(lines[1]) == n_atoms
    assert len(lines) == 2 + n_atoms + 1

    target_roles = {}
    with open(atom_map_path, newline="") as handle:
        for row in csv.DictReader(handle):
            target_roles[(int(row["target_unit_index"]), row["role"])] = (
                row["target_atom_name"])

    data_by_id = {int(row["data_atom_id"]): row for row in atom_rows}
    assert set(data_by_id) == set(data_atoms)
    assert len(atom_rows) == n_atoms
    assert len({int(row["gromacs_atom_index"]) for row in atom_rows}) == n_atoms
    assert [int(row["gromacs_atom_index"]) for row in atom_rows] == list(
        range(1, n_atoms + 1))

    # .gro coordinates are the data coordinates shifted by box_lo and /10.
    lo = []
    for axis in ("x", "y", "z"):
        raw = next(line for line in (project / "system.data").read_text(
        ).splitlines() if f"{axis}lo" in line)
        lo.append(float(raw.split()[0]))

    box = lines[-1]
    box_nm = tuple(float(box[i:i + 10]) for i in (0, 10, 20))
    for row in atom_rows:
        gro_index = int(row["gromacs_atom_index"])
        chain_ordinal = (gro_index - 1) // ATOMS_PER_CHAIN
        target_index = int(row["target_atom_index"])
        assert target_index == (gro_index - 1) % ATOMS_PER_CHAIN + 1
        assert row["chain_instance"] == f"polymer_{chain_ordinal + 1}"
        data_atom = data_atoms[int(row["data_atom_id"])]
        gro_line = lines[1 + gro_index]
        assert gro_line[10:15].strip() == row["target_atom_name"]
        expected = tuple(round((c - shift) / 10.0, 3)
                         for c, shift in zip(data_atom["coords"], lo))
        actual = tuple(float(gro_line[20 + 8 * i:28 + 8 * i])
                       for i in range(3))
        assert actual == expected
        unit_index = int(row["target_unit_index"])
        role = row["role"]
        assert row["target_atom_name"] == target_roles[(unit_index, role)]
        assert int(row["monomer_index"]) == unit_index - 1
        assert row["element"] in ("C", "H")
    for axis in range(3):
        assert box_nm[axis] == pytest.approx(
            _box_length(project, axis) / 10.0, abs=1e-5)

    top = (output_dir / "system.top").read_text()
    assert top.startswith(DEFAULTS_BLOCK)
    assert top.count("[ defaults ]") == 1
    assert top.index("[ defaults ]") < top.index("#include")
    assert f'#include "{chain_itp.resolve()}"' in top
    assert "[ system ]" in top
    assert "[ molecules ]" in top
    n_chains = n_atoms // ATOMS_PER_CHAIN
    assert f"chain {n_chains}\n" in top


def _box_length(project, axis):
    name = "xyz"[axis]
    for line in (project / "system.data").read_text().splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) == 4 and fields[2:] == [f"{name}lo", f"{name}hi"]:
            return float(fields[1]) - float(fields[0])
    raise AssertionError("box line not found")


def _assert_independent_bond_mapping(project, output_dir, chain_itp):
    """Data bonds -> target indices through atom_map must equal chain.itp."""
    atom_rows = _read_atom_map(output_dir / "atom_map.csv")
    data_to_target = {int(row["data_atom_id"]): int(row["target_atom_index"])
                      for row in atom_rows}
    instances = {}
    for row in atom_rows:
        instances.setdefault(row["chain_instance"], set()).add(
            int(row["data_atom_id"]))
    data_atoms = _parse_data_atoms(project / "system.data")
    target_bonds = _parse_itp_bonds(chain_itp)
    for instance, data_ids in instances.items():
        mapped = set()
        for a, b in _parse_data_bonds(project / "system.data"):
            if a in data_ids and b in data_ids:
                assert data_atoms[a]["mol_id"] == data_atoms[b]["mol_id"]
                mapped.add(tuple(sorted((data_to_target[a],
                                         data_to_target[b]))))
        assert mapped == target_bonds


# ----------------------------------------------------------------------
# Synthetic fixture (independent of machine-local sample files)
# ----------------------------------------------------------------------
def _synthetic_template(unit_index):
    roles = _roles(unit_index)
    elements = ["H" if role.startswith("H") else "C" for role in roles]
    coords = [[float(i), float(i % 3), 0.0] for i in range(len(roles))]
    bonds = [[i, i + 1] for i in range(len(roles) - 1)]
    return roles, elements, coords, bonds


def _build_synthetic_project(tmp_path, n_chains=2, break_bond=False):
    project = tmp_path / "project"
    build = project / "build" / "oplsaa"
    geometry = project / "geometry"
    moltemplate = project / "moltemplate" / "input"
    for directory in (build, geometry, moltemplate):
        directory.mkdir(parents=True)

    variants = {}
    templates = {}
    roles_by_unit = {}
    for unit_index in range(1, N_UNITS + 1):
        name = "first" if unit_index == 1 else (
            "end" if unit_index == N_UNITS else "middle")
        roles, elements, coords, bonds = _synthetic_template(unit_index)
        roles_by_unit[unit_index] = roles
        variants[name] = {
            "atoms": [
                {"map_num": 900000 + i, "element": elements[i],
                 "coords": coords[i]}
                for i in range(len(roles))
            ]
        }
        templates[name] = {
            "elements": elements,
            "coords": coords,
            "bonds": bonds,
            "left": 0,
            "right": len(roles) - 1,
        }
    (geometry / "geometry.json").write_text(
        json.dumps({"variants": variants}, indent=2))

    monomers = (["first"] + ["middle"] * (N_UNITS - 2) + ["end"])
    units = []
    system_lt = ['import "oplsaa.lt"', ""]
    for chain_number in range(1, n_chains + 1):
        unit_id = f"poly_{chain_number}"
        chain_file = f"{unit_id}.chain.json"
        (build / chain_file).write_text(json.dumps({
            "unit": unit_id,
            "topology": "linear",
            "monomers": monomers,
            "templates": templates,
            "junction_lengths": [1.54] * (N_UNITS - 1),
        }, indent=2))
        units.append({
            "id": unit_id,
            "kind": "polymer",
            "lt_file": f"{unit_id}.lt",
            "count": 1,
            "topology": "linear",
            "n_monomers": N_UNITS,
            "role": "film",
            "lt_class": None,
            "chain_file": chain_file,
            "coords_file": f"{unit_id}.xyz",
        })
        system_lt.append(f'import "{unit_id}.lt"')
    system_lt.append("")
    for chain_number in range(1, n_chains + 1):
        system_lt.append(
            f"polymer_{chain_number} = new poly_{chain_number}")
    (moltemplate / "system.lt").write_text("\n".join(system_lt) + "\n")

    (build / "units.json").write_text(json.dumps({
        "format_version": 2,
        "force_field": "oplsaa",
        "units": units,
    }, indent=2))

    # Reverse the role order inside each unit so the permutation is not the
    # identity at the monomer level.
    local_to_target = {}
    target_rows = []
    offset = 1
    for unit_index in range(1, N_UNITS + 1):
        roles = roles_by_unit[unit_index]
        count = len(roles)
        for local_index, role in enumerate(roles):
            target_index = offset + count - 1 - local_index
            local_to_target[(unit_index, local_index)] = target_index
            target_rows.append({
                "target_atom_index": target_index,
                "target_atom_name": f"A{target_index}",
                "target_unit_index": unit_index,
                "role": role,
                "element": "H" if role.startswith("H") else "C",
            })
        offset += count
    target_rows.sort(key=lambda row: row["target_atom_index"])
    atom_map = tmp_path / "target_atom_map.csv"
    with open(atom_map, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["target_atom_index", "target_atom_name",
                        "target_unit_index", "role", "element"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(target_rows)

    local_bonds = []
    local_offset = 0
    for unit_index in range(1, N_UNITS + 1):
        roles = roles_by_unit[unit_index]
        count = len(roles)
        local_bonds.extend([
            (local_offset + i, local_offset + i + 1)
            for i in range(count - 1)
        ])
        if unit_index < N_UNITS:
            local_bonds.append((local_offset + count - 1, local_offset + count))
        local_offset += count
    assert len(local_bonds) == ATOMS_PER_CHAIN - 1

    target_bonds = sorted(
        tuple(sorted((
            _target_index_from_offset(local_to_target, index_a),
            _target_index_from_offset(local_to_target, index_b))))
        for index_a, index_b in local_bonds
    )
    path = tmp_path / "chain.itp"
    itp_lines = ["[ moleculetype ]", "chain 3", "", "[ atoms ]"]
    for target_index in range(1, ATOMS_PER_CHAIN + 1):
        itp_lines.append(
            f"{target_index} c3 1 MOL A{target_index} {target_index} "
            "0.0 12.011")
    itp_lines.append("")
    itp_lines.append("[ bonds ]")
    for a, b in target_bonds:
        itp_lines.append(f"{a} {b} 1 0.15 200000.0")
    path.write_text("\n".join(itp_lines) + "\n")

    data_lines = [
        "LAMMPS Description", "",
        f"{n_chains * ATOMS_PER_CHAIN} atoms",
        f"{len(target_bonds) * n_chains} bonds", "",
        "  -50.0 50.0 xlo xhi",
        "  -50.0 50.0 ylo yhi",
        "  -50.0 50.0 zlo zhi", "",
        "Atoms  # full", "",
    ]
    for chain_ordinal in range(n_chains):
        mol_id = chain_ordinal + 1
        base_id = chain_ordinal * ATOMS_PER_CHAIN
        local_offset = 0
        for unit_index in range(1, N_UNITS + 1):
            roles = roles_by_unit[unit_index]
            for local_index, role in enumerate(roles):
                local = local_offset + local_index
                atom_id = base_id + local + 1
                atom_type = 2 if role.startswith("H") else 1
                data_lines.append(
                    f"{atom_id} {mol_id} {atom_type} 0.0 "
                    f"{atom_id * 0.5 - 10.0} {atom_id * 0.25} "
                    f"{-atom_id * 0.125}")
            local_offset += len(roles)
    data_lines.extend(["", "Bonds", ""])
    bond_id = 1
    for chain_ordinal in range(n_chains):
        base_id = chain_ordinal * ATOMS_PER_CHAIN
        for local_a, local_b in local_bonds:
            atom_a = base_id + local_a + 1
            atom_b = base_id + local_b + 1
            if break_bond and bond_id == 1:
                atom_b = base_id + ((local_b + 2) % ATOMS_PER_CHAIN) + 1
            data_lines.append(f"{bond_id} 1 {atom_a} {atom_b}")
            bond_id += 1
    (project / "system.data").write_text("\n".join(data_lines) + "\n")

    return {
        "project": project,
        "chain_itp": path,
        "atom_map": atom_map,
    }


def _target_index_from_offset(local_to_target, index):
    # index is a source local atom index (0..261); convert to (unit, local).
    unit_index, local_index = _source_index_parts(index)
    return local_to_target[(unit_index, local_index)]


def _source_index_parts(index):
    unit_index = 1
    offset = 0
    for unit in range(1, N_UNITS + 1):
        count = len(_roles(unit))
        if index < offset + count:
            return unit, index - offset
        offset += count
    raise AssertionError(index)


def test_synthetic_cli_converts_two_chains(tmp_path):
    fixture = _build_synthetic_project(tmp_path, n_chains=2)
    output = tmp_path / "gromacs"
    result = _run_tool(fixture["project"], output, fixture["chain_itp"],
                       fixture["atom_map"])
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in output.iterdir()) == [
        "atom_map.csv", "system.gro", "system.top"]
    _assert_gro_and_permutation(fixture["project"], output,
                                fixture["atom_map"], fixture["chain_itp"])
    _assert_independent_bond_mapping(fixture["project"], output,
                                     fixture["chain_itp"])
    atom_rows = _read_atom_map(output / "atom_map.csv")
    assert len(atom_rows) == 2 * ATOMS_PER_CHAIN
    assert atom_rows[0]["chain_instance"] == "polymer_1"
    assert atom_rows[-1]["chain_instance"] == "polymer_2"
    # Target A1 comes from the reversed local role order, i.e. local 13.
    assert atom_rows[0]["geometry_map_num"] == "900013"


def test_synthetic_cli_rejects_bond_mismatch(tmp_path):
    fixture = _build_synthetic_project(tmp_path, n_chains=2, break_bond=True)
    output = tmp_path / "gromacs"
    result = _run_tool(fixture["project"], output, fixture["chain_itp"],
                       fixture["atom_map"])
    assert result.returncode != 0
    assert "bond graph" in result.stderr
    assert not output.exists() or not any(output.iterdir())


def test_synthetic_cli_rejects_non_polymer_unit(tmp_path):
    fixture = _build_synthetic_project(tmp_path, n_chains=1)
    units_path = fixture["project"] / "build" / "oplsaa" / "units.json"
    data = json.loads(units_path.read_text())
    data["units"][0]["kind"] = "molecule"
    units_path.write_text(json.dumps(data))
    output = tmp_path / "gromacs"
    result = _run_tool(fixture["project"], output, fixture["chain_itp"],
                       fixture["atom_map"])
    assert result.returncode != 0
    assert "pure linear polymers only" in result.stderr
    assert not output.exists()


def test_synthetic_cli_rejects_ring_topology(tmp_path):
    fixture = _build_synthetic_project(tmp_path, n_chains=1)
    units_path = fixture["project"] / "build" / "oplsaa" / "units.json"
    data = json.loads(units_path.read_text())
    data["units"][0]["topology"] = "ring"
    units_path.write_text(json.dumps(data))
    output = tmp_path / "gromacs"
    result = _run_tool(fixture["project"], output, fixture["chain_itp"],
                       fixture["atom_map"])
    assert result.returncode != 0
    assert "only linear chains" in result.stderr


def test_synthetic_cli_rejects_wrong_chain_length(tmp_path):
    fixture = _build_synthetic_project(tmp_path, n_chains=1)
    units_path = fixture["project"] / "build" / "oplsaa" / "units.json"
    data = json.loads(units_path.read_text())
    data["units"][0]["n_monomers"] = 19
    units_path.write_text(json.dumps(data))
    output = tmp_path / "gromacs"
    result = _run_tool(fixture["project"], output, fixture["chain_itp"],
                       fixture["atom_map"])
    assert result.returncode != 0
    assert "requires 20 units per chain" in result.stderr


def test_synthetic_cli_rejects_triclinic_box(tmp_path):
    fixture = _build_synthetic_project(tmp_path, n_chains=1)
    data_path = fixture["project"] / "system.data"
    data_path.write_text(data_path.read_text() + "0.0 0.0 0.0 xy xz yz\n")
    output = tmp_path / "gromacs"
    result = _run_tool(fixture["project"], output, fixture["chain_itp"],
                       fixture["atom_map"])
    assert result.returncode != 0
    assert "triclinic" in result.stderr
    assert not output.exists()


def test_synthetic_cli_refuses_to_overwrite(tmp_path):
    fixture = _build_synthetic_project(tmp_path, n_chains=1)
    output = tmp_path / "gromacs"
    output.mkdir()
    (output / "system.gro").write_text("existing\n")
    result = _run_tool(fixture["project"], output, fixture["chain_itp"],
                       fixture["atom_map"])
    assert result.returncode != 0
    assert "refusing to overwrite" in result.stderr
    assert not (output / "system.top").exists()
    assert not (output / "atom_map.csv").exists()


# ----------------------------------------------------------------------
# Real cis-PIP sample (machine-local, skipped when absent)
# ----------------------------------------------------------------------
@pytest.mark.skipif(
    not (SAMPLE_PROJECT.is_dir() and SAMPLE_CHAIN_ITP.is_file()
         and SAMPLE_ATOM_MAP.is_file()),
    reason="machine-local cis-PIP sample project or reference files absent",
)
def test_real_cispip_sample_cli(tmp_path):
    output = tmp_path / "gromacs"
    result = _run_tool(SAMPLE_PROJECT, output, SAMPLE_CHAIN_ITP,
                       SAMPLE_ATOM_MAP)
    assert result.returncode == 0, result.stderr
    _assert_gro_and_permutation(SAMPLE_PROJECT, output, SAMPLE_ATOM_MAP,
                                SAMPLE_CHAIN_ITP)
    _assert_independent_bond_mapping(SAMPLE_PROJECT, output,
                                     SAMPLE_CHAIN_ITP)
    atom_rows = _read_atom_map(output / "atom_map.csv")
    assert len(atom_rows) == 524
    by_gromacs = {int(row["gromacs_atom_index"]): row for row in atom_rows}
    # Frozen PIP local-role mapping: target C1 <- local 0, C2 <- local 2.
    assert int(by_gromacs[1]["data_atom_id"]) == 1
    assert bytes((output / "system.gro").read_bytes()[-1:]) == b"\n"
    assert int(by_gromacs[2]["data_atom_id"]) == 3
    assert int(by_gromacs[6]["data_atom_id"]) == 15
    assert int(by_gromacs[263]["data_atom_id"]) == 263
    assert by_gromacs[263]["chain_instance"] == "polymer_2"
    assert by_gromacs[263]["mol_id"] == "2"
