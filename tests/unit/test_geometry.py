"""Tests for GeometryBuilder (stage 1) and geometry.json."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from AutoPoly.core.exceptions import GenerationError, ValidationError
from AutoPoly.pipeline.geometry import (
    GEOMETRY_FILENAME,
    GeometryBuilder,
    GeometryConfig,
)
from AutoPoly.models.molecule import Molecule
from AutoPoly.models.polymer import Polymer
from AutoPoly.core.system import System
from AutoPoly.monomers.monomer_generator import ChainBuilder

PE_SEQUENCE = ["CC[*]", "[*]CC[*]", "[*]CC"]
# Backbone-adjacent alkene with carbon stereo references: the two methyls
# stay explicit after the dummies are deleted, so cis/trans remains defined.
CIS_STEREO_MIDDLE = r"[*]CC(/C=C\C)C[*]"
TRANS_STEREO_MIDDLE = r"[*]CC(/C=C/C)C[*]"
ABA_SEQUENCE = [
    "CC[*]",
    "[*]CC[*]",
    "[*]CC(c1ccccc1)[*]",
    "[*]CC(c1ccccc1)[*]",
    "[*]CC(c1ccccc1)[*]",
    "[*]CC[*]",
    "[*]CC",
]
EXAMPLE_COMMODITY_POLYMERS = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "example_commodity_polymers_10.py"
)
PIP_CHAIN_DOP = 20
PIP_REFERENCE_SMILES = r"C/C(C)=C\C" * PIP_CHAIN_DOP


def _det_config(**overrides):
    """Deterministic (non-MC) geometry config."""
    return GeometryConfig(use_mc_chain_growth=False, **overrides)


def _middle_variants(data):
    """Non-mirrored middle variants in a geometry.json data dict."""
    return {
        name: variant
        for name, variant in data["variants"].items()
        if variant["variant_type"] == "middle"
        and variant["t1_variant_of"] is None
    }


def _internal_double_bond_stereo(chain_smiles, variant):
    """Stereo of the double bond inside one serialized variant.

    Variant atoms carry chain-level map numbers, so the bond can be located
    in the mapped chain graph without duplicating the geometry pipeline.
    """
    chain = Chem.MolFromSmiles(chain_smiles)
    variant_maps = {atom["map_num"] for atom in variant["atoms"]}
    bonds = [
        bond
        for bond in chain.GetBonds()
        if bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetBeginAtom().GetAtomMapNum() in variant_maps
        and bond.GetEndAtom().GetAtomMapNum() in variant_maps
    ]
    assert len(bonds) == 1
    return bonds[0].GetStereo()


def _example_pip_sequence(dop):
    """Isoprene sequence exactly as examples/example_commodity_polymers_10.py
    defines it, loaded from the script without running its ``__main__``."""
    configs = runpy.run_path(str(EXAMPLE_COMMODITY_POLYMERS))["POLYMER_CONFIGS"]
    config = configs["polyisoprene"]
    return (
        [config["first_smiles"]]
        + [config["middle_smiles"]] * (dop - 2)
        + [config["last_smiles"]]
    )


def _variant_double_bond_maps(chain_smiles, variant):
    """Map-number pair of the double bond inside one serialized variant.

    Bond orders are not serialized with the variant, so the mapped chain
    graph supplies the bond type while map numbers join it to the variant.
    """
    chain = Chem.MolFromSmiles(chain_smiles)
    variant_maps = {atom["map_num"] for atom in variant["atoms"]}
    bonds = [
        bond
        for bond in chain.GetBonds()
        if bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetBeginAtom().GetAtomMapNum() in variant_maps
        and bond.GetEndAtom().GetAtomMapNum() in variant_maps
    ]
    assert len(bonds) == 1
    return (
        bonds[0].GetBeginAtom().GetAtomMapNum(),
        bonds[0].GetEndAtom().GetAtomMapNum(),
    )


def _dihedral_deg(coords):
    """Dihedral angle (degrees) of four atom positions."""
    a, b, c, d = np.asarray(coords, dtype=float)
    axis = c - b
    axis /= np.linalg.norm(axis)
    first = a - b
    first -= np.dot(first, axis) * axis
    second = d - c
    second -= np.dot(second, axis) * axis
    return float(np.degrees(np.arctan2(
        np.dot(np.cross(axis, first), second), np.dot(first, second)
    )))


def _middle_backbone_dihedral(data):
    """Dihedral across the middle variant's double bond, from its coordinates.

    The connection-to-connection path in the variant graph marks the backbone
    neighbors used as references. The angle comes from the embedded
    coordinates, not from re-reading stereo labels out of ``smiles_mapped``.
    """
    variants = _middle_variants(data)
    assert len(variants) == 1
    variant = next(iter(variants.values()))
    first_map, second_map = _variant_double_bond_maps(
        data["chain_graphs"]["model_0"]["smiles_mapped"], variant
    )

    position_of = {atom["map_num"]: i for i, atom in enumerate(variant["atoms"])}
    adjacency = {i: set() for i in range(len(variant["atoms"]))}
    for begin, end in variant["bonds"]:
        adjacency[begin].add(end)
        adjacency[end].add(begin)

    left = variant["connection_atoms"]["left"]
    right = variant["connection_atoms"]["right"]
    previous = {left: None}
    queue = [left]
    while queue:
        node = queue.pop(0)
        if node == right:
            break
        for neighbor in adjacency[node]:
            if neighbor not in previous:
                previous[neighbor] = node
                queue.append(neighbor)
    path = []
    node = right
    while node is not None:
        path.append(node)
        node = previous[node]
    path.reverse()

    first = position_of[first_map]
    second = position_of[second_map]
    if path.index(first) > path.index(second):
        first, second = second, first
    index = path.index(first)
    assert path[index + 1] == second
    coords = [variant["atoms"][i]["coords"] for i in path[index - 1:index + 3]]
    return _dihedral_deg(coords)


class TestGeometryConfig:
    def test_legacy_positional_arguments_preserved(self):
        """The new conformer_seed must not shift the old positional fields."""
        config = GeometryConfig(
            True, 321, 45.0, 85.0, 1, 3.5, 2.5, 60.0, 7777
        )
        assert config.use_mc_chain_growth is True
        assert config.mc_max_attempts == 321
        assert config.mc_bond_angle_min == 45.0
        assert config.mc_bond_angle_max == 85.0
        assert config.mc_intrachain_exclude_neighbors == 1
        assert config.offset == 3.5
        assert config.offset_spacing == 2.5
        assert config.rotate == 60.0
        assert config.rng_seed == 7777
        assert config.conformer_seed is None


class TestLinearGeometry:
    def test_geometry_json_schema(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=2, sequence=PE_SEQUENCE, tacticity="atactic")
        result = GeometryBuilder(system, "pe", _det_config()).build([poly])

        assert result.json_path.is_file()
        data = json.loads(result.json_path.read_text())

        assert data["format_version"] == 1
        assert "autopoly_version" in data["created_with"]
        assert data["mc_config"]["use_mc_chain_growth"] is False

        # One chain graph per polymer model
        assert set(data["chain_graphs"]) == {"model_0"}
        graph = data["chain_graphs"]["model_0"]
        assert graph["atom_count"] > 0
        assert graph["smiles_mapped"]

        # first/middle/last variants + their _T1 mirrors
        variant_names = set(data["variants"])
        assert "monomer_0_0le" in variant_names
        assert "monomer_0_1i" in variant_names
        assert "monomer_0_2re" in variant_names
        assert "monomer_0_0le_T1" in variant_names
        assert data["variants"]["monomer_0_0le_T1"]["t1_variant_of"] == "monomer_0_0le"
        assert data["variants"]["monomer_0_0le"]["t1_variant_of"] is None

        # Two chains, one per model chain, with per-position placements
        assert len(data["chains"]) == 2
        for chain in data["chains"]:
            assert chain["topology"] == "linear"
            assert chain["n_monomers"] == 3
            assert len(chain["placements"]) == 3
            assert chain["radius"] > 0
            for placement in chain["placements"]:
                assert placement["variant"] in variant_names

    def test_variant_map_numbers_are_chain_atoms(self, tmp_path):
        """Every variant atom map number must exist in the chain graph."""
        from AutoPoly.pipeline.typing import mol_from_mapped_smiles

        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=ABA_SEQUENCE, tacticity="atactic")
        result = GeometryBuilder(system, "aba", _det_config()).build([poly])
        data = json.loads(result.json_path.read_text())

        chain_mol = mol_from_mapped_smiles(
            data["chain_graphs"]["model_0"]["smiles_mapped"]
        )
        chain_maps = {
            a.GetAtomMapNum() for a in chain_mol.GetAtoms() if a.GetAtomMapNum() > 0
        }
        assert len(chain_maps) == data["chain_graphs"]["model_0"]["atom_count"]

        for name, variant in data["variants"].items():
            for atom in variant["atoms"]:
                assert atom["map_num"] in chain_maps, (
                    f"{name}: map {atom['map_num']} not in chain graph"
                )
            # Within one variant, map numbers are unique
            maps = [a["map_num"] for a in variant["atoms"]]
            assert len(maps) == len(set(maps))

    def test_copolymer_keeps_distinct_middle_variants(self, tmp_path):
        """Bug B regression: chemically distinct 'middle' monomers must not
        collapse into one variant file."""
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=ABA_SEQUENCE, tacticity="atactic")
        result = GeometryBuilder(system, "aba", _det_config()).build([poly])
        data = json.loads(result.json_path.read_text())

        middle_variants = [
            name for name, v in data["variants"].items()
            if v["variant_type"] == "middle" and v["t1_variant_of"] is None
        ]
        # PE middle + PS middle = 2 distinct middle chemistries
        assert len(middle_variants) == 2

    def test_deterministic_seed_reproducibility(self, tmp_path):
        """Deterministic mode: two builds produce identical geometry.json."""
        outputs = []
        for run in (1, 2):
            system = System(out=str(tmp_path / f"run{run}"))
            poly = Polymer(chain_num=1, sequence=PE_SEQUENCE, tacticity="syndiotactic")
            result = GeometryBuilder(system, "pe", _det_config()).build([poly])
            outputs.append(result.json_path.read_text())
        assert outputs[0] == outputs[1]

    def test_mc_seed_reproducibility(self, tmp_path):
        """MC chain growth with a fixed seed produces identical placements."""
        placements = []
        for run in (1, 2):
            system = System(out=str(tmp_path / f"run{run}"))
            poly = Polymer(chain_num=1, sequence=PE_SEQUENCE, tacticity="syndiotactic")
            config = GeometryConfig(use_mc_chain_growth=True, rng_seed=1234)
            result = GeometryBuilder(system, "pe", config).build([poly])
            data = json.loads(result.json_path.read_text())
            placements.append(data["chains"][0]["placements"])
        assert placements[0] == placements[1]

    def test_same_builder_rebuilds_same_mc_placements(self, tmp_path):
        """The local MC stream is reset at every build()."""
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=PE_SEQUENCE,
                       tacticity="syndiotactic")
        builder = GeometryBuilder(
            system, "pe",
            GeometryConfig(use_mc_chain_growth=True, rng_seed=1234),
        )
        first = builder.build([poly]).data["chains"][0]["placements"]
        second = builder.build([poly]).data["chains"][0]["placements"]
        assert first == second

    def test_conformer_seed_changes_embedded_coordinates(self, tmp_path):
        coords = []
        for run, seed in ((1, 11), (2, 12)):
            system = System(out=str(tmp_path / f"run{run}"))
            poly = Polymer(chain_num=1, sequence=PE_SEQUENCE,
                           tacticity="syndiotactic")
            config = GeometryConfig(
                use_mc_chain_growth=False, conformer_seed=seed
            )
            data = GeometryBuilder(system, "pe", config).build([poly]).data
            coords.append({
                name: [atom["coords"] for atom in variant["atoms"]]
                for name, variant in data["variants"].items()
                if variant["t1_variant_of"] is None
            })
        assert coords[0] != coords[1]

    def test_seeded_build_does_not_touch_global_numpy_rng(self, tmp_path):
        np.random.seed(9876)
        before = np.random.get_state()
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=PE_SEQUENCE,
                       tacticity="syndiotactic")
        GeometryBuilder(
            system, "pe",
            GeometryConfig(use_mc_chain_growth=True, rng_seed=7,
                           conformer_seed=3),
        ).build([poly])
        after = np.random.get_state()
        assert before[0] == after[0]
        assert np.array_equal(before[1], after[1])
        assert before[2:] == after[2:]

    def test_mc_config_records_effective_conformer_seed(self, tmp_path):
        for run, config, expected in (
            (1, GeometryConfig(use_mc_chain_growth=False), 42),
            (2, GeometryConfig(use_mc_chain_growth=False,
                               conformer_seed=17), 17),
        ):
            system = System(out=str(tmp_path / f"run{run}"))
            poly = Polymer(chain_num=1, sequence=PE_SEQUENCE,
                           tacticity="syndiotactic")
            data = GeometryBuilder(system, "pe", config).build([poly]).data
            assert data["mc_config"]["conformer_seed"] == expected

    def test_mc_placements_have_transforms(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=PE_SEQUENCE, tacticity="syndiotactic")
        config = GeometryConfig(use_mc_chain_growth=True, rng_seed=7)
        result = GeometryBuilder(system, "pe", config).build([poly])
        data = json.loads(result.json_path.read_text())

        placements = data["chains"][0]["placements"]
        assert len(placements) == 3
        for p in placements:
            # MC-grown monomers always carry a translation
            assert p["translation"] is not None


class TestDoubleBondStereo:
    """Regression: cis/trans stereo in non-first monomers must survive."""

    def test_build_chain_keeps_cis_trans_stereo_after_first_monomer(self):
        chain, markers = ChainBuilder(verbose=False).build_chain(
            ["CC[*]", TRANS_STEREO_MIDDLE, CIS_STEREO_MIDDLE, "[*]CC"]
        )

        # Graph assembly is unchanged: 7 + 16 + 16 + 7 atoms in one chain.
        assert markers == [(100, 101), (102, 103), (104, 105)]
        assert chain.GetNumAtoms() == 46
        assert chain.GetNumBonds() == 45
        assert not any(atom.GetAtomicNum() == 0 for atom in chain.GetAtoms())

        double_bonds = [
            bond
            for bond in chain.GetBonds()
            if bond.GetBondType() == Chem.BondType.DOUBLE
        ]
        assert len(double_bonds) == 2
        assert [bond.GetStereo() for bond in double_bonds] == [
            Chem.BondStereo.STEREOE,
            Chem.BondStereo.STEREOZ,
        ]
        # The methyl reference atoms survive dummy deletion, so the stereo
        # assignment still has both explicit reference atoms.
        for bond in double_bonds:
            assert len(bond.GetStereoAtoms()) == 2

    def test_mixed_cis_trans_middles_get_distinct_variants(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(
            chain_num=1,
            sequence=["CC[*]", CIS_STEREO_MIDDLE, TRANS_STEREO_MIDDLE, "[*]CC"],
            tacticity="atactic",
        )
        result = GeometryBuilder(system, "cis_trans", _det_config()).build([poly])
        data = result.data

        middle = _middle_variants(data)
        assert len(middle) == 2
        for variant in middle.values():
            assert len(variant["atoms"]) == 16
            assert len(variant["bonds"]) == 15

        chain_smiles = data["chain_graphs"]["model_0"]["smiles_mapped"]
        stereo = {
            name: _internal_double_bond_stereo(chain_smiles, variant)
            for name, variant in middle.items()
        }
        positions = [
            placement["variant"].replace("_T1", "")
            for placement in data["chains"][0]["placements"]
        ]
        assert positions[1] != positions[2]
        assert {positions[1], positions[2]} == set(middle)
        assert stereo[positions[1]] == Chem.BondStereo.STEREOZ
        assert stereo[positions[2]] == Chem.BondStereo.STEREOE

    def test_identical_cis_middles_still_deduplicate(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(
            chain_num=1,
            sequence=["CC[*]", CIS_STEREO_MIDDLE, CIS_STEREO_MIDDLE, "[*]CC"],
            tacticity="atactic",
        )
        result = GeometryBuilder(system, "cis_cis", _det_config()).build([poly])
        data = result.data

        middle = _middle_variants(data)
        assert len(middle) == 1
        name, variant = next(iter(middle.items()))
        assert len(variant["atoms"]) == 16
        assert len(variant["bonds"]) == 15

        positions = [
            placement["variant"].replace("_T1", "")
            for placement in data["chains"][0]["placements"]
        ]
        assert positions[1] == positions[2] == name
        assert _internal_double_bond_stereo(
            data["chain_graphs"]["model_0"]["smiles_mapped"], variant
        ) == Chem.BondStereo.STEREOZ


class TestRingGeometry:
    def test_ring_placements(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=PE_SEQUENCE, topology="ring")
        result = GeometryBuilder(system, "ring", _det_config(offset=4.0)).build([poly])
        data = json.loads(result.json_path.read_text())

        chain = data["chains"][0]
        assert chain["topology"] == "ring"

        # Ring: monomers on a circle of radius offset * n / (2*pi)
        n = len(chain["placements"])
        expected_radius = 4.0 * n / (2 * np.pi)
        for p in chain["placements"]:
            x, y, z = p["translation"]
            assert np.hypot(x, y) == pytest.approx(expected_radius, abs=1e-6)
            assert z == 0.0
            assert p["rotation"] is not None

    def test_ring_uses_middle_variants(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=PE_SEQUENCE, topology="ring")
        result = GeometryBuilder(system, "ring", _det_config()).build([poly])
        data = json.loads(result.json_path.read_text())

        for p in data["chains"][0]["placements"]:
            name = p["variant"].replace("_T1", "")
            # Ring positions use middle-type variants (internal 'i' naming)
            assert data["variants"][name]["variant_type"] in ("ring", "middle")
            assert "i" in name.rsplit("_", 1)[-1]


class TestMoleculeGeometry:
    def test_molecule_entry(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        water = Molecule(Count=5, Smiles="O", Name="water")
        result = GeometryBuilder(system, "sol", _det_config()).build([water])
        data = json.loads(result.json_path.read_text())

        assert len(data["molecules"]) == 1
        entry = data["molecules"][0]
        assert entry["name"] == "water"
        assert entry["count"] == 5
        assert len(entry["atoms"]) == 3  # O + 2 H
        assert len(entry["bonds"]) == 2
        # Map numbers are 1..N join keys for typing
        assert sorted(a["map_num"] for a in entry["atoms"]) == [1, 2, 3]

    def test_mixed_polymer_and_molecule(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=PE_SEQUENCE)
        water = Molecule(Count=2, Smiles="O", Name="water")
        result = GeometryBuilder(system, "mix", _det_config()).build([poly, water])
        data = json.loads(result.json_path.read_text())
        assert len(data["chains"]) == 1
        assert len(data["molecules"]) == 1


class TestSingleMonomer:
    def test_dop1_chain_has_bare_placement(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=3, sequence=["CCCC"])  # butane, no wildcards
        result = GeometryBuilder(system, "single", _det_config()).build([poly])
        data = json.loads(result.json_path.read_text())

        assert len(data["chains"]) == 3
        for chain in data["chains"]:
            assert chain["n_monomers"] == 1
            placement = chain["placements"][0]
            assert placement["rotation"] is None
            assert placement["translation"] is None
            assert "single" in placement["variant"]


class TestGeometryErrors:
    def test_invalid_smiles_raises(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=1, sequence=["CC[*]", "[*]CC"])  # too short ok
        poly.sequence = ["CC[*]", "not_a_smiles[*]"]
        with pytest.raises(GenerationError):
            GeometryBuilder(system, "bad", _det_config()).build([poly])

    def test_load_missing_geometry(self, tmp_path):
        with pytest.raises(ValidationError, match="not found"):
            GeometryBuilder.load(str(tmp_path))

    def test_load_unsupported_version(self, tmp_path):
        (tmp_path / GEOMETRY_FILENAME).write_text(
            json.dumps({"format_version": 999})
        )
        with pytest.raises(ValidationError, match="format_version"):
            GeometryBuilder.load(str(tmp_path))


class TestPolyisopreneExample:
    """The example's cis-1,4-PIP templates must keep identity and cis geometry."""

    def test_chain_identity_matches_reference_smiles(self):
        chain, _ = ChainBuilder(verbose=False).build_chain(
            _example_pip_sequence(PIP_CHAIN_DOP)
        )

        assert chain.GetNumAtoms() == 262
        assert rdMolDescriptors.CalcMolFormula(chain) == "C100H162"

        double_bonds = [
            bond
            for bond in chain.GetBonds()
            if bond.GetBondType() == Chem.BondType.DOUBLE
        ]
        assert len(double_bonds) == 20
        # The first unit's double bond has two equivalent methyls, so RDKit
        # records no E/Z for it; the other 19 must be cis.
        assert double_bonds[0].GetStereo() == Chem.BondStereo.STEREONONE
        assert all(
            bond.GetStereo() == Chem.BondStereo.STEREOZ
            for bond in double_bonds[1:]
        )
        assert not any(
            bond.GetStereo() == Chem.BondStereo.STEREOE for bond in double_bonds
        )

        unlabelled = Chem.Mol(chain)
        for atom in unlabelled.GetAtoms():
            atom.SetAtomMapNum(0)
        reference = Chem.AddHs(Chem.MolFromSmiles(PIP_REFERENCE_SMILES))
        assert Chem.MolToSmiles(unlabelled) == Chem.MolToSmiles(reference)

    def test_geometry_variants_and_cis_3d(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(
            chain_num=1,
            sequence=_example_pip_sequence(3),
            tacticity="atactic",
        )
        result = GeometryBuilder(system, "pip", _det_config()).build([poly])
        data = result.data

        for variant_type, n_atoms in (("first", 14), ("middle", 13), ("last", 14)):
            variants = [
                variant
                for variant in data["variants"].values()
                if variant["variant_type"] == variant_type
                and variant["t1_variant_of"] is None
            ]
            assert len(variants) == 1
            assert len(variants[0]["atoms"]) == n_atoms

        angle = _middle_backbone_dihedral(data)
        assert abs(angle) < 180.0 - abs(angle)
