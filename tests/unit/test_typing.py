"""Tests for UnitTyper (stage 2) and multi-FF typing from one geometry."""

import json
from collections import Counter
from pathlib import Path

import pytest
from rdkit import Chem

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.core.conf import FORCE_FIELD_REGISTRY
from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
from AutoPoly.models.molecule import Molecule
from AutoPoly.monomers.monomer_generator import SMARTSTyper, AtomTypingError
from AutoPoly.forcefields.amber_typing import AmberToolsTyper
from AutoPoly.models.polymer import Polymer
from AutoPoly.core.system import System
from AutoPoly.pipeline.typing import UnitTyper
from AutoPoly.pipeline.units import UnitLibrary

PE_SEQUENCE = ["CC[*]", "[*]CC[*]", "[*]CC"]

RESEARCH_CHAIN_MOL2 = Path(
    "/home/large_storge/jrf/simulation/NN_MLP_transibility_research/"
    "calculations/cispip_h5_resp2/inputs/chain.mol2"
)


def _research_chain_smiles():
    """Read the machine-local cis-PIP chain and return a plain SMILES."""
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
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _build_geometry(tmp_path, models=None, name="pe"):
    system = System(out=str(tmp_path / "out"))
    if models is None:
        models = [Polymer(chain_num=2, sequence=PE_SEQUENCE, tacticity="syndiotactic")]
    config = GeometryConfig(use_mc_chain_growth=False)
    return GeometryBuilder(system, name, config).build(models)


def _lt_atom_types(lt_path):
    """Parse @atom types out of a .lt file's Data Atoms block."""
    types = []
    in_block = False
    for line in Path(lt_path).read_text().splitlines():
        stripped = line.strip()
        if stripped == 'write("Data Atoms") {':
            in_block = True
            continue
        if in_block and stripped == "}":
            break
        if in_block and stripped:
            parts = stripped.split()
            types.append((parts[0].split(":")[1], parts[2], float(parts[3])))
    return types


class TestTyping:
    def test_build_dir_layout_and_manifest(self, tmp_path):
        geom = _build_geometry(tmp_path)
        library = UnitTyper(geom.dir, "oplsaa").type()

        build_dir = Path(geom.dir).parent / "build" / "oplsaa"
        assert (build_dir / "units.json").is_file()
        # 2 chains -> 2 polymer units
        polymers = library.polymer_units
        assert [u.id for u in polymers] == ["poly_1", "poly_2"]
        for unit in polymers:
            assert unit.topology == "linear"
            assert unit.n_monomers == 3
            assert unit.radius > 0
            assert (build_dir / unit.lt_file).is_file()
            assert unit.anchors["head"].startswith("monomer[0]/")
            assert unit.anchors["tail"].startswith("monomer[2]/")
        # Manifest validates on disk
        library.validate(build_dir)

    def test_chain_level_typing_matches_direct_typer(self, tmp_path):
        """Types written into variant .lt files must match SMARTSTyper applied
        to the same whole chain (chain-level typing, joined by map numbers)."""
        geom = _build_geometry(tmp_path)
        UnitTyper(geom.dir, "oplsaa").type()

        data = json.loads((Path(geom.dir) / "geometry.json").read_text())
        chain_mol = Chem.MolFromSmiles(
            data["chain_graphs"]["model_0"]["smiles_mapped"], sanitize=False
        )
        chain_mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(chain_mol)
        typer = SMARTSTyper("oplsaa", verbose=False)
        typer.assign_atom_types(chain_mol)
        ref_types = {
            a.GetAtomMapNum(): a.GetProp("AtomType")
            for a in chain_mol.GetAtoms() if a.GetAtomMapNum() > 0
        }

        build_dir = Path(geom.dir).parent / "build" / "oplsaa"
        variant = data["variants"]["monomer_0_1i"]
        lt_rows = _lt_atom_types(build_dir / "monomer_0_1i.lt")
        assert len(lt_rows) == len(variant["atoms"])
        for row, atom in zip(lt_rows, variant["atoms"]):
            assert row[1] == ref_types[atom["map_num"]]

    def test_gaff2_typer_uses_ambertools_backend(self):
        typer = SMARTSTyper("gaff2", verbose=False)
        assert isinstance(typer._ambertools, AmberToolsTyper)
        assert FORCE_FIELD_REGISTRY["gaff2"]["fdefn"] is None
        assert typer.factory is None
        assert typer.fdef_path is None
        assert typer.charge_dict == {}

    def test_gaff_typer_still_uses_smarts(self):
        typer = SMARTSTyper("gaff", verbose=False)
        assert typer._ambertools is None
        assert typer.factory is not None
        assert typer.fdef_path.endswith("gaff_lt.fdefn")

    def test_gaff2_unit_typer_uses_ambertools_backend(self, tmp_path):
        geom = _build_geometry(tmp_path)
        typer = UnitTyper(geom.dir, "gaff2")
        assert isinstance(typer.typer._ambertools, AmberToolsTyper)
        assert typer.typer.factory is None
        typer.type()

    def test_gaff2_production_lt_uses_ambertools_ha(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        alkene = Molecule(Count=1, Smiles=r"CC/C(C)=C\C", Name="alkene")
        geom = GeometryBuilder(
            system, "alkene", GeometryConfig(use_mc_chain_growth=False)
        ).build([alkene])
        UnitTyper(geom.dir, "gaff2").type()

        build_dir = Path(geom.dir).parent / "build" / "gaff2"
        rows = _lt_atom_types(build_dir / "alkene.lt")
        types = [row[1] for row in rows]
        assert types.count("@atom:ha") == 1
        assert types.count("@atom:hc") == 11
        assert types.count("@atom:c3") == 4
        assert types.count("@atom:c2") == 2

    @pytest.mark.skipif(
        not RESEARCH_CHAIN_MOL2.is_file(),
        reason="machine-local cis-PIP research chain is unavailable",
    )
    def test_cispip_262_production_unit_typer_uses_ambertools(self, tmp_path):
        smiles = _research_chain_smiles()
        system = System(out=str(tmp_path / "out"))
        molecule = Molecule(Count=1, Smiles=smiles, Name="cispip")
        geom = GeometryBuilder(
            system, "cispip", GeometryConfig(use_mc_chain_growth=False)
        ).build([molecule])
        typer = UnitTyper(geom.dir, "gaff2")
        assert isinstance(typer.typer._ambertools, AmberToolsTyper)
        typer.type()

        rows = _lt_atom_types(
            Path(geom.dir).parent / "build" / "gaff2" / "cispip.lt"
        )
        assert Counter(row[1] for row in rows) == {
            "@atom:c3": 60,
            "@atom:c2": 40,
            "@atom:hc": 142,
            "@atom:ha": 20,
        }

    def test_gaff2_backend_error_is_wrapped(self, monkeypatch):
        typer = SMARTSTyper("gaff2", verbose=False)

        def fail(_mol):
            raise ValidationError("synthetic backend failure")

        monkeypatch.setattr(typer._ambertools, "assign_atom_types", fail)
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        with pytest.raises(AtomTypingError, match="GAFF2 atom typing failed"):
            typer.assign_atom_types(mol)

    def test_gaff_gasteiger_charges(self, tmp_path):
        """GAFF typing writes Gasteiger charges computed on the full chain."""
        geom = _build_geometry(tmp_path)
        UnitTyper(geom.dir, "gaff").type()

        build_dir = Path(geom.dir).parent / "build" / "gaff"
        rows = _lt_atom_types(build_dir / "monomer_0_1i.lt")
        charges = [r[2] for r in rows]
        # Gasteiger charges on a real chain are non-trivial and roughly balanced
        assert any(abs(q) > 1e-6 for q in charges)
        assert sum(charges) == pytest.approx(0.0, abs=0.05)

    def test_gaff2_gasteiger_charges(self, tmp_path):
        """GAFF2 typing writes Gasteiger charges computed on the full chain."""
        geom = _build_geometry(tmp_path)
        typer = UnitTyper(geom.dir, "gaff2")
        assert isinstance(typer.typer._ambertools, AmberToolsTyper)
        typer.type()

        build_dir = Path(geom.dir).parent / "build" / "gaff2"
        rows = _lt_atom_types(build_dir / "monomer_0_1i.lt")
        charges = [r[2] for r in rows]
        assert any(abs(q) > 1e-6 for q in charges)
        assert sum(charges) == pytest.approx(0.0, abs=0.05)

    @pytest.mark.parametrize("ff", ["gaff", "gaff2"])
    def test_gaff_molecule_gasteiger_charges(self, tmp_path, ff):
        """Small molecules under GAFF/GAFF2 get Gasteiger charges (no table)."""
        system = System(out=str(tmp_path / "out"))
        water = Molecule(Count=2, Smiles="O", Name="water")
        geom = GeometryBuilder(
            system, "sol", GeometryConfig(use_mc_chain_growth=False)
        ).build([water])
        typer = UnitTyper(geom.dir, ff)
        if ff == "gaff2":
            assert isinstance(typer.typer._ambertools, AmberToolsTyper)
        else:
            assert typer.typer._ambertools is None
        typer.type()

        build_dir = Path(geom.dir).parent / "build" / ff
        rows = _lt_atom_types(build_dir / "water.lt")
        charges = [r[2] for r in rows]
        # Water: negative O, positive Hs, neutral overall (4-decimal output)
        assert any(abs(q) > 1e-6 for q in charges)
        assert sum(charges) == pytest.approx(0.0, abs=1e-3)

    def test_oplsaa_charges_from_charge_dict(self, tmp_path):
        geom = _build_geometry(tmp_path)
        UnitTyper(geom.dir, "oplsaa").type()
        build_dir = Path(geom.dir).parent / "build" / "oplsaa"
        rows = _lt_atom_types(build_dir / "monomer_0_2re.lt")
        # OPLS-AA alkane charges from the .fdefn table (methyl C is non-zero)
        assert any(abs(q) > 1e-6 for _, _, q in rows)

    @pytest.mark.parametrize(
        "smiles,n_alpha_h",
        [
            ("CCNC(=O)C", 2),
            ("CNC(=O)C", 3),
            ("CCN(CC)C(=O)C", 4),
        ],
    )
    def test_oplsaa_amide_n_alkyl_h_types(self, smiles, n_alpha_h):
        """H on the C adjacent to amide/urea N use OPLS-AA type 911."""
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        typer = SMARTSTyper("oplsaa", verbose=False)
        typer.assign_atom_types(mol)

        types = []
        for atom in mol.GetAtoms():
            assert atom.HasProp("AtomType"), (
                f"atom {atom.GetIdx()} ({atom.GetSymbol()}) is untyped"
            )
            types.append(atom.GetProp("AtomType"))

        assert types.count("@atom:911") == n_alpha_h
        charge = sum(typer.charge_dict.get(t, 0.0) for t in types)
        assert charge == pytest.approx(0.0, abs=1e-6)

    def test_oplsaa_pu_fragment_has_no_placeholder_hydrogens(self, tmp_path):
        """Carbamate N-alkyl C-H in a PU fragment type as 911, not '@atom:h'."""
        system = System(out=str(tmp_path / "out"))
        fragment = Molecule(
            Count=1,
            Smiles="COCCCCOC(=O)NCCCCCCNC(=O)OC",
            Name="pu_frag",
        )
        geom = GeometryBuilder(
            system, "pu_frag", GeometryConfig(use_mc_chain_growth=False)
        ).build([fragment])
        UnitTyper(geom.dir, "oplsaa").type()

        build_dir = Path(geom.dir).parent / "build" / "oplsaa"
        types = Counter(row[1] for row in _lt_atom_types(build_dir / "pu_frag.lt"))
        assert types["@atom:h"] == 0
        assert types["@atom:911"] == 4
        assert types["@atom:244"] == 2

    def test_multi_ff_typing_from_one_geometry(self, tmp_path):
        """One geometry can be typed under multiple force fields."""
        geom = _build_geometry(tmp_path)
        lib_oplsaa = UnitTyper(geom.dir, "oplsaa").type()
        lib_gaff2 = UnitTyper(geom.dir, "gaff2").type()

        base = Path(geom.dir).parent / "build"
        assert (base / "oplsaa" / "units.json").is_file()
        assert (base / "gaff2" / "units.json").is_file()
        # Same unit structure, different typing
        assert [u.id for u in lib_oplsaa.units] == [u.id for u in lib_gaff2.units]
        types_o = {r[1] for r in _lt_atom_types(base / "oplsaa" / "monomer_0_1i.lt")}
        types_g = {r[1] for r in _lt_atom_types(base / "gaff2" / "monomer_0_1i.lt")}
        assert types_o != types_g  # different force fields -> different types

    def test_poly_lt_contains_stored_transforms(self, tmp_path):
        geom = _build_geometry(tmp_path)
        UnitTyper(geom.dir, "oplsaa").type()
        build_dir = Path(geom.dir).parent / "build" / "oplsaa"
        poly_lt = (build_dir / "poly_1.lt").read_text()

        assert 'import "oplsaa.lt"' in poly_lt
        assert "poly_1 inherits OPLSAA {" in poly_lt
        assert "monomer[0] = new monomer_0_0le" in poly_lt
        assert "write('Data Bond List')" in poly_lt
        # Deterministic placement: monomer 1 rotated 90 deg about x
        assert ".rot(90.0000,1.0000,0.0000,0.0000)" in poly_lt

    def test_molecule_typing(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        water = Molecule(Count=4, Smiles="O", Name="water")
        geom = GeometryBuilder(
            system, "sol", GeometryConfig(use_mc_chain_growth=False)
        ).build([water])
        library = UnitTyper(geom.dir, "oplsaa").type()

        water_units = [u for u in library.units if u.id == "water"]
        assert len(water_units) == 1
        assert water_units[0].kind == "molecule"
        assert water_units[0].count == 4
        build_dir = Path(geom.dir).parent / "build" / "oplsaa"
        assert (build_dir / "water.lt").is_file()

    def test_molecule_radius_derived_from_geometry(self, tmp_path):
        """Collision radius comes from conformer size, not a fixed default."""
        system = System(out=str(tmp_path / "out"))
        water = Molecule(Count=1, Smiles="O", Name="water")
        benzene = Molecule(Count=1, Smiles="c1ccccc1", Name="benzene")
        geom = GeometryBuilder(
            system, "sol", GeometryConfig(use_mc_chain_growth=False)
        ).build([water, benzene])
        library = UnitTyper(geom.dir, "oplsaa").type()

        radii = {u.id: u.radius for u in library.units}
        # Small molecule: tighter than the legacy fixed 3.0 A default
        assert 1.5 <= radii["water"] < 3.0
        # Larger molecule: sphere grows beyond the old default to fit
        assert radii["benzene"] > 3.0
        assert radii["benzene"] > radii["water"]

    def test_dop1_radius_derived_from_geometry(self, tmp_path):
        """DOP=1 chains packing as molecule-like units get derived radii."""
        system = System(out=str(tmp_path / "out"))
        butane = Polymer(chain_num=2, sequence=["CCCC"])
        geom = GeometryBuilder(
            system, "dop1", GeometryConfig(use_mc_chain_growth=False)
        ).build([butane])
        library = UnitTyper(geom.dir, "oplsaa").type()

        assert len(library.units) > 0
        for u in library.units:
            assert u.kind == "molecule"
            # Butane spans ~4 A end-to-end: beyond the legacy 3.0 A default
            assert u.radius > 3.0

    def test_invalid_force_field_raises(self, tmp_path):
        geom = _build_geometry(tmp_path)
        with pytest.raises(ValidationError, match="Invalid force_field"):
            UnitTyper(geom.dir, "charmm")

    def test_missing_geometry_raises(self, tmp_path):
        with pytest.raises(Exception, match="not found"):
            UnitTyper(str(tmp_path / "nope"), "oplsaa")

    def test_manifest_round_trip_from_disk(self, tmp_path):
        geom = _build_geometry(tmp_path)
        UnitTyper(geom.dir, "oplsaa").type()
        build_dir = Path(geom.dir).parent / "build" / "oplsaa"
        loaded = UnitLibrary.load(build_dir)
        assert loaded.force_field == "oplsaa"
        assert len(loaded.polymer_units) == 2
        loaded.validate(build_dir)
