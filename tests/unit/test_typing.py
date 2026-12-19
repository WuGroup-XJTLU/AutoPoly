"""Tests for UnitTyper (stage 2) and multi-FF typing from one geometry."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from rdkit import Chem

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
from AutoPoly.models.molecule import Molecule
from AutoPoly.monomers.monomer_generator import AtomTypingError, SMARTSTyper
from AutoPoly.models.polymer import Polymer
from AutoPoly.core.system import System
from AutoPoly.pipeline.typing import UnitTyper, mol_from_mapped_smiles
from AutoPoly.pipeline.units import UnitLibrary

PE_SEQUENCE = ["CC[*]", "[*]CC[*]", "[*]CC"]
POLYACETYLENE = ["C=C[*]"] + ["[*]C=C[*]"] * 6 + ["[*]C=C"]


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
        UnitTyper(geom.dir, "gaff2").type()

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
        UnitTyper(geom.dir, ff).type()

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
        "smiles,n_alpha_h,h_type",
        [
            ("CCNC(=O)C", 2, "@atom:60"),
            ("CNC(=O)C", 3, "@atom:60"),
            ("CCN(CC)C(=O)C", 4, "@atom:1042"),
        ],
    )
    def test_oplsaa_amide_n_alkyl_h_types(self, smiles, n_alpha_h, h_type):
        """
        H on the C bonded to an amide N: alkane H (OPLS/2020 type 60) in
        secondary amides, "H on CT: tertiary amide" (1042) in tertiary ones.

        911 is the alpha H of amines (different LJ); secondary-amide alkyl
        groups take alkane parameters with the 242/244 carbons.
        """
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        typer = SMARTSTyper("oplsaa", verbose=False)
        typer.assign_atom_types(mol)

        types = [atom.GetProp("AtomType") for atom in mol.GetAtoms()]
        alpha_h = [
            types[h.GetIdx()]
            for n in mol.GetAtoms() if n.GetSymbol() == "N"
            for c in n.GetNeighbors() if c.GetSymbol() == "C" and not c.GetIsAromatic()
            and not any(o.GetSymbol() == "O" for o in c.GetNeighbors())
            for h in c.GetNeighbors() if h.GetSymbol() == "H"
        ]
        assert alpha_h == [h_type] * n_alpha_h
        charge = sum(typer.charge_dict[t] for t in types)
        assert charge == pytest.approx(0.0, abs=1e-6)

    def test_oplsaa_pu_fragment_has_no_placeholder_hydrogens(self, tmp_path):
        """Carbamate N-alkyl CH2 in a PU fragment: 244 with alkane H, no placeholders."""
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
        assert types["@atom:911"] == 0
        assert types["@atom:244"] == 2
        charges = [row[2] for row in _lt_atom_types(build_dir / "pu_frag.lt")]
        assert round(sum(charges), 4) == 0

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
        # monomer 1 carries the rotation/translation stored in geometry.json
        placement = geom.data["chains"][0]["placements"][1]
        angle = placement["rotation"]["angle_deg"]
        ax, ay, az = placement["rotation"]["axis"]
        x, y, z = placement["translation"]
        assert (f"monomer[1] = new {placement['variant']}"
                f".rot({angle:.4f},{ax:.4f},{ay:.4f},{az:.4f})"
                f".move({x:.4f},{y:.4f},{z:.4f})") in poly_lt

    def test_molecule_typing(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        water = Molecule(Count=4, Smiles="O", Name="water")
        geom = GeometryBuilder(
            system, "sol", GeometryConfig(use_mc_chain_growth=False)
        ).build([water])
        library = UnitTyper(geom.dir, "gaff").type()

        water_units = [u for u in library.units if u.id == "water"]
        assert len(water_units) == 1
        assert water_units[0].kind == "molecule"
        assert water_units[0].count == 4
        build_dir = Path(geom.dir).parent / "build" / "gaff"
        assert (build_dir / "water.lt").is_file()
        types = [row[1] for row in _lt_atom_types(build_dir / "water.lt")]
        assert types == ["@atom:ow", "@atom:hw", "@atom:hw"]

    def test_oplsaa_water_is_tip3p(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        water = Molecule(Count=2, Smiles="O", Name="water")
        geom = GeometryBuilder(
            system, "sol", GeometryConfig(use_mc_chain_growth=False)
        ).build([water])
        UnitTyper(geom.dir, "oplsaa").type()
        rows = _lt_atom_types(Path(geom.dir).parent / "build" / "oplsaa" / "water.lt")
        assert [r[1] for r in rows] == ["@atom:9999", "@atom:9998", "@atom:9998"]
        assert [r[2] for r in rows] == [-0.834, 0.417, 0.417]

    def test_untyped_molecule_raises(self, tmp_path):
        """Atoms the table cannot type stop stage 2 (no element placeholder)."""
        system = System(out=str(tmp_path / "out"))
        phosphate = Molecule(Count=1, Smiles="COP(=O)(OC)OC", Name="tmp")
        geom = GeometryBuilder(
            system, "sol", GeometryConfig(use_mc_chain_growth=False)
        ).build([phosphate])
        with pytest.raises(AtomTypingError, match="match no oplsaa atom-type rule"):
            UnitTyper(geom.dir, "oplsaa").type()

    def test_molecule_radius_derived_from_geometry(self, tmp_path):
        """Collision radius comes from conformer size, not a fixed default."""
        system = System(out=str(tmp_path / "out"))
        water = Molecule(Count=1, Smiles="O", Name="water")
        benzene = Molecule(Count=1, Smiles="c1ccccc1", Name="benzene")
        geom = GeometryBuilder(
            system, "sol", GeometryConfig(use_mc_chain_growth=False)
        ).build([water, benzene])
        library = UnitTyper(geom.dir, "gaff").type()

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


def _written_chain(build_dir, poly="poly_1"):
    """
    Variant per position, per-position {atom id: (type, charge)} and the
    junction bonds (pos, atom id, pos, atom id) of a written poly_N.lt.
    """
    text = (build_dir / f"{poly}.lt").read_text()
    names = re.findall(r"monomer\[\d+\] = new (\w+)", text)
    atoms = [{aid: (t.split(":")[-1], q)
              for aid, t, q in _lt_atom_types(build_dir / f"{name}.lt")}
             for name in names]
    junctions = [
        (int(i), a, int(j), b) for i, a, j, b in re.findall(
            r"\$atom:monomer\[(\d+)\]/(\w+)\s+\$atom:monomer\[(\d+)\]/(\w+)",
            text)
    ]
    return names, atoms, junctions


class TestPositionDependentTypes:
    """A variant is reused at every position with its chemistry; positions
    whose types differ (context beyond the monomer) get their own variant."""

    @pytest.mark.parametrize("ff", ["gaff", "gaff2"])
    def test_polyacetylene_paired_types_alternate(self, tmp_path, ff):
        """GAFF's ce/cf alternate along the conjugated backbone with a period
        of two monomers: each C=C is ce=cf or cf=ce and each junction single
        bond joins equal types (ce-ce, cf-cf), as antechamber types
        octatetraene (c2 ce ce cf cf ce ce c2). Reusing one middle variant
        made every junction a ce-cf (double-bond) term."""
        models = [Polymer(chain_num=2, sequence=POLYACETYLENE)]
        geom = _build_geometry(tmp_path, models, name="pa")
        UnitTyper(geom.dir, ff).type()
        build_dir = Path(geom.dir).parent / "build" / ff

        for poly in ("poly_1", "poly_2"):
            names, atoms, junctions = _written_chain(build_dir, poly)
            bases = [n.replace("_T1", "") for n in names]
            assert set(bases[1:-1]) == {"monomer_0_1i", "monomer_0_1i_p2"}
            assert bases[1:-1:2] == ["monomer_0_1i"] * 3
            carbons = [[t for aid, (t, _) in a.items() if aid.startswith("C")]
                       for a in atoms]
            assert "c2" in carbons[0] and "c2" in carbons[-1]   # CH2= ends
            for c in carbons[1:-1]:
                assert sorted(c) == ["ce", "cf"]          # C=C: ce=cf
            assert len(junctions) == len(names) - 1
            for i, a, j, b in junctions:
                assert atoms[i][a][0] == atoms[j][b][0]   # single: ce-ce/cf-cf
                assert atoms[i][a][0] in ("ce", "cf")
            total = sum(q for a in atoms for _, q in a.values())
            assert abs(total) < 1e-6

    def test_pe_writes_one_middle_variant(self, tmp_path):
        """No context-dependent types: nothing is split."""
        geom = _build_geometry(tmp_path, [Polymer(
            chain_num=1, sequence=["CC[*]"] + ["[*]CC[*]"] * 5 + ["[*]CC"])])
        for ff in ("oplsaa", "gaff2"):
            UnitTyper(geom.dir, ff).type()
            build_dir = Path(geom.dir).parent / "build" / ff
            assert not list(build_dir.glob("*_p*.lt"))
            names, _, _ = _written_chain(build_dir)
            assert {n.replace("_T1", "") for n in names[1:-1]} == {"monomer_0_1i"}

    def test_split_variants_match_whole_chain_typing(self, tmp_path):
        """Every written position carries the whole-chain types of its atoms
        (joined through the map numbers of the split variants)."""
        models = [Polymer(chain_num=1, sequence=POLYACETYLENE)]
        geom = _build_geometry(tmp_path, models, name="pa")
        typer = UnitTyper(geom.dir, "gaff")
        typer.type()
        chain_mol = mol_from_mapped_smiles(
            geom.data["chain_graphs"]["model_0"]["smiles_mapped"])
        SMARTSTyper("gaff", verbose=False).assign_atom_types(chain_mol)
        ref = {a.GetAtomMapNum(): a.GetProp("AtomType").split(":")[-1]
               for a in chain_mol.GetAtoms()}
        build_dir = Path(geom.dir).parent / "build" / "gaff"
        names, atoms, _ = _written_chain(build_dir)
        variants = typer.geometry["variants"]
        for name, written in zip(names, atoms):
            entry = variants[name]
            for k, a in enumerate(entry["atoms"]):
                aid = f"{a['element']}{k + 1}"
                assert written[aid][0] == ref[a["map_num"]]
        # the split variant is joined to another position's atoms
        base = {a["map_num"] for a in variants["monomer_0_1i"]["atoms"]}
        split = {a["map_num"] for a in variants["monomer_0_1i_p2"]["atoms"]}
        assert split and not base & split
        assert any("_p2" in n for n in names)
