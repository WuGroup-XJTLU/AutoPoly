"""Tests for the vendored AmberTools GAFF2 atom typer."""

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.forcefields import amber_typing
from AutoPoly.forcefields.amber_typing import (
    DEFAULT_BUNDLE_DIR,
    EXPECTED_DEF_SHA256,
    AmberToolsTyper,
)

RUNTIME_FILES = (
    "bin/wrapped_progs/antechamber",
    "bin/atomtype",
    "bin/bondtype",
    "lib/libcifparse.so",
    "dat/antechamber/APS.DAT",
    "dat/antechamber/ATOMTYPE_GFF2.DEF",
    "dat/antechamber/CORR_NAME_TYPE.DAT",
)

RESEARCH_CHAIN_MOL2 = Path(
    "/home/large_storge/jrf/simulation/NN_MLP_transibility_research/"
    "calculations/cispip_h5_resp2/inputs/chain.mol2"
)
RESEARCH_CHAIN_ITP = Path(
    "/home/large_storge/jrf/simulation/NN_MLP_transibility_research/"
    "calculations/cispip_h5_resp2/inputs/chain.itp"
)


def _embed(smiles, seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert mol is not None
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    return mol


def _type_counts(mol):
    counts = Counter()
    for atom in mol.GetAtoms():
        prop = atom.GetProp("AtomType")
        assert prop.startswith("@atom:")
        counts[prop[len("@atom:"):]] += 1
    return dict(counts)


def _snapshot(mol):
    if mol.GetNumConformers():
        conformer = mol.GetConformer()
        coords = tuple(
            tuple(round(value, 6) for value in conformer.GetAtomPosition(i))
            for i in range(mol.GetNumAtoms())
        )
    else:
        coords = None
    bonds = tuple(
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(),
         bond.GetBondType().name, bond.GetIsAromatic())
        for bond in mol.GetBonds()
    )
    maps = tuple(atom.GetAtomMapNum() for atom in mol.GetAtoms())
    charges = tuple(atom.GetFormalCharge() for atom in mol.GetAtoms())
    return coords, bonds, maps, charges


def _parse_mol2_types(text):
    types = []
    in_atoms = False
    for line in text.splitlines():
        if line.startswith("@<TRIPOS>ATOM"):
            in_atoms = True
            continue
        if line.startswith("@<TRIPOS>BOND"):
            break
        if in_atoms and line.strip():
            types.append(line.split()[5])
    return types


def _run_mdl_antechamber(mol):
    """Run the bundled antechamber with the old MDL input, as a test oracle."""
    typer = AmberToolsTyper()
    with typer._isolated_workdir() as (workdir, amberhome):
        input_path = workdir / "molecule.mdl"
        output_path = workdir / "typed.mol2"
        input_path.write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
        env = {
            "AMBERHOME": str(amberhome),
            "PATH": os.defpath,
            "LC_ALL": "C",
            "LANG": "C",
            "LD_LIBRARY_PATH": str(amberhome / "lib"),
            "HOME": str(workdir),
            "TMPDIR": str(workdir),
        }
        proc = subprocess.run(
            [
                str(typer._antechamber),
                "-fi", "mdl", "-fo", "mol2", "-at", "gaff2", "-j", "4",
                "-s", "0", "-i", input_path.name, "-o", output_path.name,
            ],
            cwd=str(workdir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120.0,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return _parse_mol2_types(output_path.read_text())


def _read_cispip_chain_mol2():
    """Load the research chain MOL2 after a temporary RDKit format fix."""
    lines = RESEARCH_CHAIN_MOL2.read_text().splitlines()
    fixed = []
    state = None
    for line in lines:
        if line.startswith("@<TRIPOS>MOLECULE"):
            fixed.append(line)
            state = "molecule"
            continue
        if state == "molecule":
            if line.strip():
                fixed.append(line)
            continue
        if line.startswith("@<TRIPOS>ATOM"):
            state = "atom"
            fixed.append(line)
            continue
        if line.startswith("@<TRIPOS>BOND"):
            state = "bond"
            fixed.append(line)
            continue
        if state == "atom" and line.strip():
            parts = line.split()
            parts[5] = parts[5].split(".")[0]
            fixed.append(" ".join(parts))
        elif line.strip():
            fixed.append(line)
    fixed.extend([
        "@<TRIPOS>SUBSTRUCTURE",
        "1 UNL1 1 TEMP 0 **** **** 0 ROOT",
        "",
    ])
    mol = Chem.MolFromMol2Block("\n".join(fixed), sanitize=False,
                                removeHs=False)
    assert mol is not None
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    return mol


def _read_cispip_itp_types():
    lines = RESEARCH_CHAIN_ITP.read_text().splitlines()
    start = lines.index("[ atoms ]")
    types = []
    for line in lines[start + 1:]:
        if line.strip().startswith("["):
            break
        if not line.strip() or line.strip().startswith(";"):
            continue
        types.append(line.split()[1])
    return types


class TestBundle:
    def test_manifest_pins_every_runtime_file(self):
        manifest = json.loads(
            (DEFAULT_BUNDLE_DIR / "manifest.json").read_text()
        )
        assert manifest["schema"] == "autopoly.ambertools_bundle/1"
        assert manifest["ambertools_version"] == "26.0"
        assert manifest["platform"] == "linux-x86_64"
        assert manifest["atomtype_gff2_def_sha256"] == EXPECTED_DEF_SHA256
        for rel in RUNTIME_FILES:
            spec = manifest["files"][rel]
            path = DEFAULT_BUNDLE_DIR / rel
            assert path.is_file(), rel
            assert path.stat().st_size == spec["size"], rel
            assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
            if spec["executable"]:
                assert os.access(path, os.X_OK), rel
        assert (
            manifest["files"]["dat/antechamber/ATOMTYPE_GFF2.DEF"]["sha256"]
            == EXPECTED_DEF_SHA256
        )
        typer = AmberToolsTyper()
        assert typer.charge_dict == {}

    def test_tampered_size_is_rejected(self, tmp_path):
        dest = tmp_path / "bundle"
        shutil.copytree(DEFAULT_BUNDLE_DIR, dest)
        target = dest / "dat/antechamber/APS.DAT"
        target.write_bytes(target.read_bytes() + b"\n")
        with pytest.raises(ValidationError, match="size mismatch"):
            AmberToolsTyper(bundle_dir=dest)

    def test_missing_executable_bit_is_rejected(self, tmp_path):
        dest = tmp_path / "bundle"
        shutil.copytree(DEFAULT_BUNDLE_DIR, dest)
        os.chmod(dest / "bin/atomtype", 0o644)
        with pytest.raises(ValidationError, match="not executable"):
            AmberToolsTyper(bundle_dir=dest)

    def test_unsupported_platform_is_rejected(self, monkeypatch):
        monkeypatch.setattr(amber_typing.sys, "platform", "win32")
        with pytest.raises(ValidationError, match="linux-x86_64"):
            AmberToolsTyper()

    def test_bundle_path_with_spaces(self, tmp_path):
        dest = tmp_path / "bundle with space"
        shutil.copytree(DEFAULT_BUNDLE_DIR, dest)
        mol = _embed("CCO")
        AmberToolsTyper(bundle_dir=dest).assign_atom_types(mol)
        assert _type_counts(mol) == {
            "c3": 2, "oh": 1, "hc": 3, "h1": 2, "ho": 1,
        }


class TestRepresentativeTypes:
    @pytest.mark.parametrize(
        "smiles, expected",
        [
            # cis-PIP alkene fragment: the single vinylic H falls through to ha.
            (r"CC/C(C)=C\C", {"c3": 4, "c2": 2, "hc": 11, "ha": 1}),
            # Fluoroethene: one h4 on the F-bearing sp2 carbon, two ha.
            ("FC=C", {"c2": 2, "f": 1, "h4": 1, "ha": 2}),
            ("CCO", {"c3": 2, "oh": 1, "hc": 3, "h1": 2, "ho": 1}),
            ("C1CCCCC1", {"c6": 6, "hc": 12}),
            ("CCN", {"c3": 2, "n8": 1, "hc": 3, "h1": 2, "hn": 2}),
            ("c1ccccc1", {"ca": 6, "ha": 6}),
            # Heteroaromatic probes: pyridine and pyrrole.
            ("c1ccncc1", {"ca": 5, "nb": 1, "ha": 3, "h4": 2}),
            ("c1cc[nH]c1", {"cc": 2, "cd": 2, "na": 1, "ha": 2,
                            "h4": 2, "hn": 1}),
            # Conjugated/ionic carboxylates.
            ("[O-]C=O", {"c": 1, "o": 2, "h5": 1}),
            ("CC(=O)[O-]", {"c3": 1, "c": 1, "o": 2, "hc": 3}),
        ],
        ids=[
            "cispip_alkene", "fluoroethene", "ethanol", "cyclohexane",
            "ethylamine", "benzene", "pyridine", "pyrrole", "formate",
            "acetate",
        ],
    )
    def test_expected_gaff2_types(self, smiles, expected):
        mol = _embed(smiles)
        returned = AmberToolsTyper().assign_atom_types(mol)
        assert returned is mol
        assert _type_counts(mol) == expected


class TestInvariants:
    def test_atom_state_and_charges_are_unchanged(self):
        mol = _embed(r"CC/C(C)=C\C")
        for index, atom in enumerate(mol.GetAtoms()):
            atom.SetAtomMapNum(index + 1)
        before = _snapshot(mol)
        before_smiles = Chem.MolToSmiles(mol, canonical=True)

        AmberToolsTyper().assign_atom_types(mol)

        assert _snapshot(mol) == before
        assert Chem.MolToSmiles(mol, canonical=True) == before_smiles
        assert not any(
            atom.HasProp("_GasteigerCharge") for atom in mol.GetAtoms()
        )
        assert all(
            atom.GetProp("AtomType").startswith("@atom:")
            for atom in mol.GetAtoms()
        )

    def test_repeated_and_concurrent_calls(self):
        typer = AmberToolsTyper()
        sequential_mols = [_embed("CCO", seed=i) for i in range(4)]
        for mol in sequential_mols:
            typer.assign_atom_types(mol)
        sequential = [tuple(atom.GetProp("AtomType")
                            for atom in mol.GetAtoms())
                      for mol in sequential_mols]

        concurrent_mols = [_embed("CCO", seed=10 + i) for i in range(4)]

        def type_one(mol):
            typer.assign_atom_types(mol)
            return tuple(atom.GetProp("AtomType") for atom in mol.GetAtoms())

        with ThreadPoolExecutor(max_workers=4) as pool:
            concurrent = list(pool.map(type_one, concurrent_mols))
        assert concurrent == sequential

    def test_missing_conformer_uses_zero_placeholders(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AmberToolsTyper().assign_atom_types(mol)
        assert _type_counts(mol) == {
            "c3": 2, "oh": 1, "hc": 3, "h1": 2, "ho": 1,
        }

    def test_2d_conformer_is_accepted(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.Compute2DCoords(mol)
        AmberToolsTyper().assign_atom_types(mol)
        assert _type_counts(mol) == {
            "c3": 2, "oh": 1, "hc": 3, "h1": 2, "ho": 1,
        }

    def test_dummy_atom_is_rejected(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("C*"))
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for index in range(mol.GetNumAtoms()):
            conformer.SetAtomPosition(index, (float(index), 0.0, 0.0))
        mol.AddConformer(conformer)
        with pytest.raises(ValidationError, match="dummy atoms"):
            AmberToolsTyper().assign_atom_types(mol)

    def test_timeout_is_reported(self):
        mol = _embed("CCO")
        with pytest.raises(ValidationError, match="timed out"):
            AmberToolsTyper(timeout_s=1e-9).assign_atom_types(mol)

    def test_invalid_timeout_is_rejected(self):
        with pytest.raises(ValidationError, match="timeout_s"):
            AmberToolsTyper(timeout_s=0)

    def test_type_absent_from_gaff2_lt_is_rejected(self, monkeypatch):
        monkeypatch.setattr(amber_typing, "_GAFF2_TYPES_CACHE", {"ha"})
        mol = _embed("CCO")
        with pytest.raises(ValidationError, match="not declared"):
            AmberToolsTyper().assign_atom_types(mol)

    def test_du_type_is_rejected(self):
        mol = _embed("CCO")
        rows = [(1, "C1", "DU")]
        rows.extend(
            (index + 2, f"C{index + 2}", "c3")
            for index in range(mol.GetNumAtoms() - 1)
        )
        with pytest.raises(ValidationError, match="untyped as DU"):
            AmberToolsTyper._validate_types(rows, mol)

    def test_over_999_atoms_succeeds(self):
        """MOL2 input avoids the old MDL reader ceiling on long chains."""
        mol = Chem.AddHs(Chem.MolFromSmiles("C" * 400))
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for index in range(mol.GetNumAtoms()):
            conformer.SetAtomPosition(
                index, (index * 1.25, (index % 3) * 0.5, (index % 5) * 0.3)
            )
        mol.AddConformer(conformer)
        assert mol.GetNumAtoms() == 1202

        start = time.perf_counter()
        AmberToolsTyper().assign_atom_types(mol)
        duration = time.perf_counter() - start
        print(f"\n1202-atom MOL2 typing: {duration:.3f}s")

        assert _type_counts(mol) == {"c3": 400, "hc": 802}
        for index in range(400):
            assert mol.GetAtomWithIdx(index).GetProp("AtomType") == "@atom:c3"
        for index in range(400, 1202):
            assert mol.GetAtomWithIdx(index).GetProp("AtomType") == "@atom:hc"


class TestMol2Format:
    def test_no_blank_lines_and_exact_counts(self):
        mol = _embed("CCO")
        text = amber_typing._serialize_mol2(mol)
        lines = text.splitlines()
        assert lines == [line for line in lines if line != ""]
        assert lines[0] == "@<TRIPOS>MOLECULE"
        assert lines[1] == "molecule"
        assert lines[2] == (
            f"{mol.GetNumAtoms()} {mol.GetNumBonds()} 0 0 0"
        )
        assert lines[3] == "SMALL"
        assert lines[4] == "USER_CHARGES"
        assert lines[5] == "@<TRIPOS>ATOM"

    def test_atom_names_ids_and_element_types(self):
        mol = _embed("CCO")
        text = amber_typing._serialize_mol2(mol)
        lines = text.splitlines()
        atom_start = lines.index("@<TRIPOS>ATOM") + 1
        bond_start = lines.index("@<TRIPOS>BOND")
        atom_rows = lines[atom_start:bond_start]
        assert len(atom_rows) == mol.GetNumAtoms()
        for index, row in enumerate(atom_rows):
            parts = row.split()
            atom = mol.GetAtomWithIdx(index)
            assert int(parts[0]) == index + 1
            assert parts[1] == f"{atom.GetSymbol()}{index + 1}"
            assert parts[5] == atom.GetSymbol()
        bond_rows = lines[bond_start + 1:lines.index("@<TRIPOS>SUBSTRUCTURE")]
        assert len(bond_rows) == mol.GetNumBonds()

    def test_aromatic_bonds_are_ar(self):
        mol = _embed("c1ccccc1")
        lines = amber_typing._serialize_mol2(mol).splitlines()
        bond_start = lines.index("@<TRIPOS>BOND")
        bond_rows = lines[bond_start + 1:lines.index("@<TRIPOS>SUBSTRUCTURE")]
        orders = [row.split()[3] for row in bond_rows]
        assert len(orders) == mol.GetNumBonds() == 12
        assert orders.count("ar") == 6
        assert orders.count("1") == 6

    def test_unsupported_bond_type_is_rejected(self):
        editable = Chem.RWMol()
        editable.AddAtom(Chem.Atom(6))
        editable.AddAtom(Chem.Atom(6))
        editable.AddBond(0, 1, Chem.BondType.DATIVE)
        mol = editable.GetMol()
        conformer = Chem.Conformer(2)
        conformer.SetAtomPosition(0, (0.0, 0.0, 0.0))
        conformer.SetAtomPosition(1, (1.5, 0.0, 0.0))
        mol.AddConformer(conformer)
        with pytest.raises(ValidationError, match="unsupported RDKit bond type"):
            amber_typing._serialize_mol2(mol)

    def test_mol2_and_mdl_inputs_agree(self):
        probes = [
            r"CC/C(C)=C\C", "FC=C", "CCO", "C1CCCCC1", "CCN",
            "c1ccccc1", "c1ccncc1", "c1cc[nH]c1", "[O-]C=O",
            "CC(=O)[O-]",
        ]
        for smiles in probes:
            mol = _embed(smiles)
            typed = Chem.Mol(mol)
            AmberToolsTyper().assign_atom_types(typed)
            mol2_types = [
                atom.GetProp("AtomType").split(":", 1)[1]
                for atom in typed.GetAtoms()
            ]
            mdl_types = _run_mdl_antechamber(mol)
            assert mol2_types == mdl_types, smiles


@pytest.mark.skipif(
    not (RESEARCH_CHAIN_MOL2.is_file() and RESEARCH_CHAIN_ITP.is_file()),
    reason="machine-local cis-PIP research chain is unavailable",
)
def test_cispip_262_atom_chain_matches_current_itp():
    mol = _read_cispip_chain_mol2()
    before = _snapshot(mol)
    itp_types = _read_cispip_itp_types()

    AmberToolsTyper().assign_atom_types(mol)

    assert _type_counts(mol) == {"c3": 60, "c2": 40, "hc": 142, "ha": 20}
    assert [atom.GetProp("AtomType").split(":", 1)[1]
            for atom in mol.GetAtoms()] == itp_types
    assert _snapshot(mol) == before
