"""Junction torsion distributions: model, classification, growth, regrowth."""
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from AutoPoly import Polymer, System
from AutoPoly.mc import ChainGrowthMC, CollisionDetector
from AutoPoly.mc.chain_growth import (
    DETERMINISTIC_TORSIONS,
    dihedral_angle,
    grow_chain_deterministic,
)
from AutoPoly.mc.junction_torsions import (
    CONJUGATED_SIGMA,
    FREE,
    PLANAR_SIGMA,
    JunctionTorsion,
)
from AutoPoly.packing.chain_regrowth import ChainTemplate, ObstacleAwareGrower
from AutoPoly.packing.collision_geometry import PeriodicVoxelGrid
from AutoPoly.pipeline.geometry import (
    GeometryBuilder,
    GeometryConfig,
    classify_junction,
)
from AutoPoly.pipeline.unit_coords import chain_template_data, placement_matrix

PE = ["CC[*]"] + ["[*]CC[*]"] * 8 + ["[*]CC"]
NYLON6 = ["CC(=O)[*]"] + ["[*]NCCCCCC(=O)[*]"] * 5 + ["[*]NC"]
PET = ["C[*]"] + ["[*]OCCOC(=O)c1ccc(cc1)C(=O)[*]"] * 4 + ["[*]OC"]


def _wrap(x):
    return (x + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class TestModel:
    def test_planar_target_normalised(self):
        assert JunctionTorsion.planar(360.0).states == (0.0,)
        assert JunctionTorsion.planar(-180.0).states == (180.0,)
        assert JunctionTorsion.planar(540.0).states == (180.0,)
        assert JunctionTorsion.planar(180.0).sigma == PLANAR_SIGMA
        assert JunctionTorsion.conjugated(180.0).sigma == CONJUGATED_SIGMA

    def test_planar_samples_are_gaussian_about_the_state(self):
        model = JunctionTorsion.planar(180.0)
        x = _wrap(np.degrees(model.sample_many(np.random.default_rng(1),
                                               20000)) - 180.0)
        assert np.mean(x) == pytest.approx(0.0, abs=0.3)
        assert np.std(x) == pytest.approx(PLANAR_SIGMA, rel=0.03)

    def test_ris_samples_hit_the_three_states(self):
        model = JunctionTorsion.ris()
        x = np.degrees(model.sample_many(np.random.default_rng(2), 20000))
        state = np.array([min((180.0, 60.0, -60.0),
                              key=lambda s: abs(_wrap(t - s))) for t in x])
        assert np.mean(state == 180.0) == pytest.approx(0.5, abs=0.015)
        assert np.mean(state == 60.0) == pytest.approx(0.25, abs=0.015)
        assert np.mean(state == -60.0) == pytest.approx(0.25, abs=0.015)

    def test_free_sampling_keeps_the_uniform_draw(self):
        """A free junction draws exactly what the uniform sampling drew."""
        a, b = np.random.default_rng(7), np.random.default_rng(7)
        assert FREE.sample(a) == b.uniform(0, 2 * np.pi)
        assert np.array_equal(FREE.sample_many(a, 5),
                              b.uniform(0.0, 2.0 * np.pi, 5))

    def test_round_trip(self):
        for model in (FREE, JunctionTorsion.ris((3, 4)),
                      JunctionTorsion.planar(0.0, (1, 2))):
            assert JunctionTorsion.from_dict(
                json.loads(json.dumps(model.to_dict()))) == model
        assert JunctionTorsion.from_dict(None) == FREE

    def test_ordered(self):
        assert FREE.ordered(DETERMINISTIC_TORSIONS) == DETERMINISTIC_TORSIONS
        assert JunctionTorsion.ris().ordered(DETERMINISTIC_TORSIONS) == \
            DETERMINISTIC_TORSIONS
        order = JunctionTorsion.planar(180.0).ordered(DETERMINISTIC_TORSIONS)
        assert order[:3] == (180.0, 185.0, 175.0)
        assert all(abs(_wrap(t - 180.0)) <= 30.0 for t in order[:13])
        assert abs(_wrap(order[-1] - 180.0)) == pytest.approx(180.0)
        order = JunctionTorsion.planar(0.0).ordered(DETERMINISTIC_TORSIONS)
        assert order[0] == 0.0 and abs(_wrap(order[-1])) == 180.0


# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------
def _classify(smiles, a, b, c, d):
    mol = Chem.MolFromSmiles(smiles)
    atom = mol.GetAtomWithIdx
    return classify_junction(
        mol.GetBondBetweenAtoms(b, c),
        None if a is None else atom(a), atom(b), atom(c),
        None if d is None else atom(d), atoms=(0, 1))


class TestClassification:
    @pytest.mark.parametrize("smiles", ["CC(=O)NC", "CC(=O)OC", "CC(=O)SC",
                                        "CC(=S)NC"])
    def test_carbonyl_hetero_junctions_are_planar_trans(self, smiles):
        # C0 C1(=X2) Y3 C4: backbone C0 and C4 anti
        assert _classify(smiles, 0, 1, 3, 4) == \
            JunctionTorsion.planar(180.0, (0, 1))
        assert _classify(smiles, 4, 3, 1, 0) == \
            JunctionTorsion.planar(180.0, (0, 1))

    def test_carbonyl_oxygen_reference_is_syn(self):
        # reference atom on the carbonyl side = the carbonyl O itself
        assert _classify("CC(=O)NC", 2, 1, 3, 4).states == (0.0,)
        assert _classify("CC(=O)NC", 4, 3, 1, 2).states == (0.0,)

    def test_urethane_carbonate_and_aramid(self):
        assert _classify("COC(=O)NC", 0, 1, 2, 4).states == (180.0,)
        assert _classify("COC(=O)OC", 0, 1, 2, 4).states == (180.0,)
        # O0=C1(c2...) N8 c9: aryl amide junction C1-N8
        assert _classify("O=C(c1ccccc1)Nc1ccccc1", 2, 1, 8, 9).kind == \
            "planar"

    def test_conjugated_junction_is_s_trans(self):
        model = _classify("C=CC=C", 0, 1, 2, 3)
        assert model.kind == "planar" and model.states == (180.0,)
        assert model.sigma == CONJUGATED_SIGMA
        # C0=C1(C2)-C3=C4: reference C2 is not C1's double-bond partner
        assert _classify("C=C(C)C=C", 2, 1, 3, 4).states == (0.0,)

    def test_sp3_junctions_are_rotational_isomeric(self):
        assert _classify("CCCC", 0, 1, 2, 3) == JunctionTorsion.ris((0, 1))
        assert _classify("CCOC", 0, 1, 2, 3).kind == "ris"

    @pytest.mark.parametrize("smiles,atoms", [
        ("c1ccccc1-c1ccccc1", (0, 5, 6, 7)),     # aryl-aryl
        ("COc1ccccc1", (0, 1, 2, 3)),            # aryl ether
        ("CC(=O)c1ccccc1", (0, 1, 3, 4)),        # aryl ketone
        ("CCC(=O)C", (0, 1, 2, 4)),              # sp3-sp2
        ("C1CCCCC1", (5, 0, 1, 2)),              # ring bond
        ("CC=CC", (0, 1, 2, 3)),                 # double bond
        ("c1ccc2ccccc2c1", (0, 1, 2, 3)),        # aromatic bond
    ])
    def test_other_junctions_are_free(self, smiles, atoms):
        assert _classify(smiles, *atoms) is FREE

    def test_missing_reference_atom_is_free(self):
        assert _classify("CC(=O)NC", None, 1, 3, 4) is FREE
        assert _classify("CCCC", 0, 1, 2, None) is FREE


# ----------------------------------------------------------------------
# Stage 1
# ----------------------------------------------------------------------
def _build(tmp_path, sequence, chains=2, **config):
    config.setdefault("use_mc_chain_growth", True)
    config.setdefault("rng_seed", 3)
    config.setdefault("conformer_seed", 3)
    return json.loads(GeometryBuilder(
        System(out=str(tmp_path / "out")), "p", GeometryConfig(**config),
    ).build([Polymer(chain_num=chains, sequence=sequence)]
            ).json_path.read_text())


def _junction_dihedrals(chain, variants, transforms=None):
    """(model, dihedral in deg) of every junction of a chain."""
    world, records = [], []
    for k, p in enumerate(chain["placements"]):
        v = variants[p["variant"]]
        if transforms is None:
            R = placement_matrix(p.get("rotation"))
            t = (np.zeros(3) if p.get("translation") is None
                 else np.asarray(p["translation"], dtype=float))
        else:
            R, t = transforms[k]
        world.append(np.array([a["coords"] for a in v["atoms"]]) @ R.T + t)
        records.append(v)
    out = []
    for k, data in enumerate(chain["junction_torsions"]):
        model = JunctionTorsion.from_dict(data)
        a, d = model.atoms
        b = records[k]["connection_atoms"]["right"]
        c = records[k + 1]["connection_atoms"]["left"]
        out.append((model, np.degrees(dihedral_angle(
            world[k][a], world[k][b], world[k + 1][c], world[k + 1][d]))))
    return out


def _off_state(model, phi):
    return min(abs(_wrap(phi - s)) for s in model.states)


class TestStageOne:
    def test_nylon_junctions_are_trans_amides(self, tmp_path):
        geometry = _build(tmp_path, NYLON6)
        for chain in geometry["chains"]:
            assert len(chain["junction_torsions"]) == len(NYLON6) - 1
            for model, phi in _junction_dihedrals(chain,
                                                  geometry["variants"]):
                assert model.kind == "planar"
                assert _off_state(model, phi) < 4 * PLANAR_SIGMA

    def test_pe_junctions_take_rotational_isomeric_states(self, tmp_path):
        geometry = _build(tmp_path, PE)
        pairs = [pair for chain in geometry["chains"]
                 for pair in _junction_dihedrals(chain, geometry["variants"])]
        assert {m.kind for m, _ in pairs} == {"ris"}
        assert max(_off_state(m, phi) for m, phi in pairs) < 45.0

    def test_pet_has_planar_ester_junctions(self, tmp_path):
        geometry = _build(tmp_path, PET)
        kinds = [d["kind"] for d in geometry["chains"][0]["junction_torsions"]]
        # the methyl cap (reference atom: one of its H, so the states
        # are its staggered positions) and the planar O-C(=O) esters
        assert kinds[0] == "ris" and set(kinds[1:]) == {"planar"}
        for chain in geometry["chains"]:
            for model, phi in _junction_dihedrals(chain,
                                                  geometry["variants"]):
                if model.kind == "planar":
                    assert _off_state(model, phi) < 4 * PLANAR_SIGMA

    def test_deterministic_placement_uses_planar_states(self, tmp_path):
        geometry = _build(tmp_path, NYLON6, use_mc_chain_growth=False)
        for model, phi in _junction_dihedrals(geometry["chains"][0],
                                              geometry["variants"]):
            assert _off_state(model, phi) <= 30.0 + 1e-6

    def test_ring_and_single_monomer_chains_have_none(self, tmp_path):
        ring = GeometryBuilder(
            System(out=str(tmp_path / "ring")), "r",
            GeometryConfig(rng_seed=3),
        ).build([Polymer(chain_num=1, sequence=PE, topology="ring")]).data
        assert "junction_torsions" not in ring["chains"][0]
        single = _build(tmp_path / "single", ["CCO"], chains=1)
        assert "junction_torsions" not in single["chains"][0]

    def test_growth_with_free_models_is_unchanged(self, tmp_path):
        """All-free distributions draw what uniform sampling drew."""
        builder = GeometryBuilder(System(out=str(tmp_path)), "pe",
                                  GeometryConfig(rng_seed=3))
        data = builder.build([Polymer(chain_num=1, sequence=PE)]).data
        templates = [
            builder._template_from_variant(p["variant"],
                                           data["variants"][p["variant"]])
            for p in data["chains"][0]["placements"]]

        def grow(**kwargs):
            mc = ChainGrowthMC(CollisionDetector(((-300.0, 300.0),) * 3),
                               10000, rng=np.random.default_rng(4))
            return mc.grow_chain_from_templates(templates, **kwargs)

        a = grow()
        b = grow(junction_torsions=[FREE] * (len(templates) - 1))
        assert all(np.allclose(p.world_coords, q.world_coords)
                   for p, q in zip(a, b))
        planar = [JunctionTorsion.planar(180.0)] * (len(templates) - 1)
        # deterministic placement takes the planar state first
        transforms = grow_chain_deterministic(templates,
                                              junction_torsions=planar)
        assert len(transforms) == len(templates)


# ----------------------------------------------------------------------
# Regrowth (stage 3)
# ----------------------------------------------------------------------
def _template(geometry, chain=0):
    return ChainTemplate(chain_template_data(
        "u", geometry["chains"][chain], geometry["variants"]))


def _regrow(tpl, seed, max_tilt=35.0):
    lengths = [80.0, 80.0, 80.0]
    grid = PeriodicVoxelGrid([0.0, 0.0, 0.0], lengths, 0.5)
    grower = ObstacleAwareGrower(grid, lengths, max_tilt=max_tilt)
    transforms = grower.grow(tpl, np.random.default_rng(seed))
    assert transforms is not None
    return transforms


class TestRegrowth:
    def test_sidecar_carries_the_distributions(self, tmp_path):
        geometry = _build(tmp_path, NYLON6)
        tpl = _template(geometry)
        assert len(tpl.torsions) == tpl.n - 1
        assert all(tpl.torsion(j).kind == "planar" for j in range(tpl.n - 1))

    @pytest.mark.parametrize("seed", [1, 2])
    def test_regrown_amides_stay_trans(self, tmp_path, seed):
        geometry = _build(tmp_path, NYLON6)
        tpl = _template(geometry)
        # no tilt: the sampled torsion is the junction dihedral
        transforms = _regrow(tpl, seed, max_tilt=0.0)
        chain = geometry["chains"][0]
        for model, phi in _junction_dihedrals(chain, geometry["variants"],
                                              transforms):
            assert _off_state(model, phi) < 4 * PLANAR_SIGMA

    def test_geometry_without_distributions_regrows_uniformly(self,
                                                              tmp_path):
        geometry = _build(tmp_path, NYLON6)
        chain = dict(geometry["chains"][0])
        old = dict(chain)
        old.pop("junction_torsions")
        free = dict(chain, junction_torsions=[FREE.to_dict()] *
                    (len(chain["placements"]) - 1))
        a = _regrow(ChainTemplate(chain_template_data(
            "u", old, geometry["variants"])), 3)
        b = _regrow(ChainTemplate(chain_template_data(
            "u", free, geometry["variants"])), 3)
        assert ChainTemplate(chain_template_data(
            "u", old, geometry["variants"])).torsions is None
        assert all(np.allclose(Ra, Rb) and np.allclose(ta, tb)
                   for (Ra, ta), (Rb, tb) in zip(a, b))


# ----------------------------------------------------------------------
# Regrowth with backbone conformers (stage 2 sidecar)
# ----------------------------------------------------------------------
def test_conformer_class_names():
    from AutoPoly.packing.chain_regrowth import conformer_class
    assert conformer_class("monomer_0_1i", 2) == "monomer_0_1i_c2"
    assert conformer_class("monomer_0_1i_c3_T1", 5) == "monomer_0_1i_c5_T1"
    assert conformer_class("monomer_0_1i_p4_c1", 7) == "monomer_0_1i_p4_c7"
    assert conformer_class("monomer_0_1i_T1", 1) == "monomer_0_1i_c1_T1"


@pytest.fixture(scope="module")
def typed(tmp_path_factory):
    """Typed PE 20-mer (oplsaa): build dir, chain unit, its sidecar."""
    from AutoPoly.pipeline.typing import UnitTyper
    tmp = tmp_path_factory.mktemp("conformers")
    geometry = GeometryBuilder(
        System(out=str(tmp / "out")), "pe",
        GeometryConfig(rng_seed=3, conformer_seed=3),
    ).build([Polymer(chain_num=1, sequence=["CC[*]"] + ["[*]CC[*]"] * 18
                     + ["[*]CC"], tacticity="atactic")])
    library = UnitTyper(geometry.dir, "oplsaa").type()
    unit = next(u for u in library.units if u.kind == "polymer")
    build = Path(library.source_dir)
    return build, unit, ChainTemplate.load(build / unit.chain_file)


class TestRegrowthConformers:
    def test_sidecar_lists_the_conformers_of_each_position(self, typed):
        build, _, tpl = typed
        middle = [k for k in range(tpl.n) if tpl.alternatives[k] is not None]
        assert middle == list(range(1, tpl.n - 1))
        for k in middle:
            names, weights, indices = tpl.alternatives[k]
            assert weights.sum() == pytest.approx(1.0)
            assert indices == sorted(indices)
            # same mirror image as the chain's own variant
            mirror = tpl.monomers[k].endswith("_T1")
            assert all(n.endswith("_T1") == mirror for n in names)
            for name in names:
                assert (build / f"{name}.lt").is_file()
                assert tpl.coords(name).shape == tpl.local(k).shape

    def test_regrowth_draws_conformers_and_rewrites_classes(self, typed):
        import re
        from AutoPoly.packing.chain_regrowth import regrown_class_text
        build, unit, tpl = typed
        lengths = [80.0, 80.0, 80.0]
        grower = ObstacleAwareGrower(
            PeriodicVoxelGrid([0.0, 0.0, 0.0], lengths, 0.5), lengths)
        transforms = grower.grow(tpl, np.random.default_rng(5))
        assert transforms is not None
        assert len(grower.names) == tpl.n
        choices = tpl.conformer_choices(grower.names)
        assert any(c is not None for c in choices)
        text = regrown_class_text(build / unit.lt_file, "poly_1__x",
                                  transforms, choices)
        classes = re.findall(r"monomer\[\d+\] = new (\S+?)\.rot", text)
        assert classes == grower.names
        imports = set(re.findall(r'import "(\S+)\.lt"', text))
        assert set(grower.names) <= imports
        assert all((build / f"{c}.lt").is_file() for c in imports
                   if c.startswith("monomer"))
        # a conformer keeps the left part of its repeat unit: the chain
        # is connected at every junction
        world = [tpl.coords(n) @ R.T + t
                 for n, (R, t) in zip(grower.names, transforms)]
        for k in range(tpl.n - 1):
            b = tpl.templates[grower.names[k]]["right"]
            c = tpl.templates[grower.names[k + 1]]["left"]
            assert np.linalg.norm(world[k][b] - world[k + 1][c]) == \
                pytest.approx(tpl.junctions[k], abs=1e-6)

    def test_grafting_templates_have_no_alternatives(self, typed):
        _, _, tpl = typed
        data = chain_template_data("u", {"placements": [
            {"variant": n, "rotation": None, "translation": None}
            for n in tpl.monomers], "topology": "linear"},
            {n: {"atoms": [{"element": e, "coords": c} for e, c in
                           zip(t["elements"], t["coords"])],
                 "bonds": t["bonds"],
                 "connection_atoms": {"left": t["left"],
                                      "right": t["right"]},
                 "open_valence": t["open_valence"]}
             for n, t in tpl.templates.items()})
        assert "alternatives" not in data
