"""Backbone conformer libraries: stage 1 sampling, chain growth, typing."""

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from AutoPoly.core.system import System
from AutoPoly.mc import ChainGrowthMC, CollisionDetector
from AutoPoly.mc.chain_growth import dihedral_angle
from AutoPoly.models.polymer import Polymer
from AutoPoly.monomers.monomer_generator import SMARTSTyper
from AutoPoly.pipeline.backbone_conformers import (
    COLUMN,
    TRANS,
    _CappedFragment,
    backbone_path,
    conformer_library,
)
from AutoPoly.pipeline.geometry import (
    GeometryBuilder,
    GeometryConfig,
    conformer_index,
    variant_root,
)
from AutoPoly.pipeline.typing import UnitTyper, mol_from_mapped_smiles

PE = ["CC[*]"] + ["[*]CC[*]"] * 6 + ["[*]CC"]
NYLON6 = ["CC(=O)[*]"] + ["[*]NCCCCCC(=O)[*]"] * 4 + ["[*]NC"]
PMMA = ["CC(C)(C(=O)OC)[*]"] + ["[*]CC(C)(C(=O)OC)[*]"] * 3 + ["[*]CC(C)C(=O)OC"]
PIB = ["CC(C)(C)[*]"] + ["[*]CC(C)(C)[*]"] * 3 + ["[*]CC(C)C"]
PEO = ["CCO[*]"] + ["[*]CCO[*]"] * 4 + ["[*]CCO"]
PU = ["C[*]"] + ["[*]OCCCCOC(=O)NCCCCCCNC(=O)[*]"] * 3 + ["[*]OC"]
PC = (["C[*]"] + ["[*]Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC(=O)[*]"] * 12
      + ["[*]OC"])


def _build(tmp_path, sequence, chains=2, name="p", tacticity="atactic",
           **config):
    config.setdefault("use_mc_chain_growth", True)
    config.setdefault("rng_seed", 3)
    return GeometryBuilder(System(out=str(tmp_path / "out")), name,
                           GeometryConfig(**config)).build(
        [Polymer(chain_num=chains, sequence=sequence, tacticity=tacticity)])


def _conformers(variants, base="monomer_0_1i"):
    return {n: v for n, v in variants.items() if v.get("conformer_of") == base}


def _backbone_torsions(entry):
    """Backbone torsions (deg) from left cap to right cap of a variant."""
    conn = entry["connection_atoms"]
    xyz = np.array([a["coords"] for a in entry["atoms"]])
    path = backbone_path(len(xyz), entry["bonds"], conn["left"], conn["right"])
    caps = [xyz[conn[side]] + 1.53 * np.asarray(entry["open_valence"][side])
            for side in ("left", "right")]
    points = [caps[0], *xyz[path], caps[1]]
    return [np.degrees(dihedral_angle(*points[i:i + 4]))
            for i in range(len(points) - 3)]


def _zigzag(n, bond=2.5):
    """
    All-trans carbon chain (no H) with its two open valences; long bonds
    keep every torsion state free of overlaps.
    """
    angle = np.radians(112.0)
    coords = [np.zeros(3)]
    for i in range(1, n):
        step = bond * np.array([np.sin(angle / 2),
                                (-1) ** i * np.cos(angle / 2), 0.0])
        coords.append(coords[-1] + step)
    coords = np.array(coords)
    bonds = [(i, i + 1) for i in range(n - 1)]
    # the cap bonds continue the zigzag
    left = coords[0] - (coords[2] - coords[1])
    right = coords[-1] + (coords[-3] - coords[-2]) * -1
    vl = (left - coords[0]) / np.linalg.norm(left - coords[0])
    vr = (right - coords[-1]) / np.linalg.norm(right - coords[-1])
    return coords, bonds, vl, vr


class TestConformerLibrary:
    """pipeline.backbone_conformers on its own (no RDKit)."""

    def test_stratified_torsion_frequencies(self):
        """Every torsion is trans in half the rows and gauche+/- in a
        quarter each (weights sum the rows of each conformer)."""
        coords, bonds, vl, vr = _zigzag(6)
        rotatable = [(i, i + 1) for i in range(5)]
        library = conformer_library(["C"] * 6, coords, bonds, 0, 5, vl, vr,
                                    rotatable, seed=(1, 2))
        assert 1 < len(library) <= len(COLUMN)
        assert sum(c.weight for c in library) == pytest.approx(1.0)
        for k in range(len(rotatable)):
            share = Counter()
            for c in library:
                share[c.torsions[k]] += c.weight
            assert share[TRANS] == pytest.approx(0.5)
            assert share[60.0] == pytest.approx(0.25)
            assert share[-60.0] == pytest.approx(0.25)

    def test_torsions_are_set_and_geometry_kept(self):
        coords, bonds, vl, vr = _zigzag(6)
        rotatable = [(i, i + 1) for i in range(5)]
        frag = _CappedFragment(["C"] * 6, coords, bonds, 0, 5, vl, vr,
                               rotatable)
        for c in conformer_library(["C"] * 6, coords, bonds, 0, 5, vl, vr,
                                   rotatable, seed=(4,)):
            x = np.vstack([c.coords, c.coords[0] + 1.53 * c.left_valence,
                           c.coords[-1] + 1.53 * c.right_valence])
            measured = [np.degrees(dihedral_angle(*x[[p, a, b, q]]))
                        for p, a, b, q, _ in frag.torsions]
            assert np.allclose(np.cos(np.radians(measured)),
                               np.cos(np.radians(c.torsions)), atol=1e-6)
            assert np.allclose(np.sin(np.radians(measured)),
                               np.sin(np.radians(c.torsions)), atol=1e-6)
            # rigid rotations: bonds keep their lengths, the left end and
            # its open valence stay where they were
            for i, j in bonds:
                assert np.linalg.norm(c.coords[i] - c.coords[j]) == \
                    pytest.approx(np.linalg.norm(coords[i] - coords[j]))
            assert np.allclose(c.coords[:2], coords[:2])
            assert np.allclose(c.left_valence, vl)

    def test_no_rotatable_bond_no_library(self):
        coords, bonds, vl, vr = _zigzag(4)
        assert conformer_library(["C"] * 4, coords, bonds, 0, 3, vl, vr,
                                 [], seed=(1,)) == []

    def test_seeded(self):
        coords, bonds, vl, vr = _zigzag(6)
        rotatable = [(i, i + 1) for i in range(5)]
        runs = [[c.torsions for c in conformer_library(
            ["C"] * 6, coords, bonds, 0, 5, vl, vr, rotatable, seed=(7, 1))]
            for _ in range(2)]
        assert runs[0] == runs[1]


class TestGeometryLibraries:
    """Stage 1: libraries of middle variants and their use in MC growth."""

    def test_pe_library_and_placements(self, tmp_path):
        data = _build(tmp_path, PE).data
        variants = data["variants"]
        confs = _conformers(variants)
        assert sorted(c["conformer"]["torsions"][0] for c in confs.values()) \
            == [-60.0, 60.0, 180.0]
        assert sum(c["conformer"]["weight"] for c in confs.values()) == \
            pytest.approx(1.0)
        for name, entry in confs.items():
            torsion = _backbone_torsions(entry)[0]
            assert np.cos(np.radians(torsion - entry["conformer"]["torsions"][0])) \
                == pytest.approx(1.0)
            mirror = variants[f"{name}_T1"]
            assert mirror["t1_variant_of"] == name
            assert mirror["conformer_of"] == "monomer_0_1i_T1"
            assert variant_root(variants, f"{name}_T1") == "monomer_0_1i"
            assert conformer_index(variants, f"{name}_T1") == \
                entry["conformer"]["index"]
            # same atoms (join key of stage 2) as the base variant
            assert [a["map_num"] for a in entry["atoms"]] == \
                [a["map_num"] for a in variants["monomer_0_1i"]["atoms"]]
        for chain in data["chains"]:
            names = [p["variant"] for p in chain["placements"]]
            assert all(variants[n].get("conformer_of") for n in names[1:-1])
            assert not any(variants[n].get("conformer_of")
                           for n in (names[0], names[-1]))

    def test_sp3_and_free_bonds_of_nylon(self, tmp_path):
        """Nylon-6: the four CH2-CH2 torsions take RIS states; N-CH2 and
        CH2-C(=O) (an sp2 atom) one of eight values 45 deg apart from the
        embedded one."""
        variants = _build(tmp_path, NYLON6, chains=1).data["variants"]
        base = _backbone_torsions(variants["monomer_0_1i"])
        for entry in _conformers(variants).values():
            torsions = _backbone_torsions(entry)
            values = entry["conformer"]["torsions"]
            assert len(values) == len(torsions) == 6
            for k, value in enumerate(values):
                assert np.cos(np.radians(torsions[k] - value)) == \
                    pytest.approx(1.0)
            assert all(v in (TRANS, 60.0, -60.0) for v in values[1:-1])
            for k in (0, len(torsions) - 1):
                step = (torsions[k] - base[k]) % 45.0
                assert min(step, 45.0 - step) == pytest.approx(0.0, abs=1e-4)

    def test_library_is_unbiased(self, tmp_path):
        """Nylon-6: the weighted mean square span of the library (left to
        right cap) matches that of all overlap-free torsion combinations
        (the old 8-row library with the fewest overlaps was 17% above)."""
        import itertools

        variants = _build(tmp_path, NYLON6, chains=1).data["variants"]
        base = variants["monomer_0_1i"]
        conn = base["connection_atoms"]
        xyz = np.array([a["coords"] for a in base["atoms"]])
        path = backbone_path(len(xyz), base["bonds"], conn["left"],
                             conn["right"])
        frag = _CappedFragment(
            [a["element"] for a in base["atoms"]], xyz, base["bonds"],
            conn["left"], conn["right"],
            np.asarray(base["open_valence"]["left"]),
            np.asarray(base["open_valence"]["right"]),
            list(zip(path[:-1], path[1:])))
        n = frag.n

        def span2(x):
            return float(np.sum((x[n + 1] - x[n]) ** 2))

        embedded = _backbone_torsions(base)
        states = [[((embedded[0] + 45.0 * k + 180) % 360 - 180, 1 / 8)
                   for k in range(8)]]
        states += [[(TRANS, .5), (60.0, .25), (-60.0, .25)]] * 4
        states += [[((embedded[-1] + 45.0 * k + 180) % 360 - 180, 1 / 8)
                    for k in range(8)]]
        limit = min(1.0, frag.clearance(frag.coords)) - 1e-6
        total = weight = 0.0
        for combo in itertools.product(*states):
            x = frag.build([v for v, _ in combo])
            if frag.clearance(x) >= limit:
                w = float(np.prod([q for _, q in combo]))
                total += w * span2(x)
                weight += w
        library = sum(c["conformer"]["weight"] * span2(
            frag.build(c["conformer"]["torsions"]))
            for c in _conformers(variants).values())
        assert library == pytest.approx(total / weight, rel=0.1)

    def test_planar_bonds_inside_units_keep_their_torsion(self, tmp_path):
        """PU: the urethane O-C(=O), C(=O)-N and N-C(=O) bonds inside the
        repeat unit keep the embedded (trans) value; all other path
        bonds are sampled."""
        variants = _build(tmp_path, PU, chains=1).data["variants"]
        base = _backbone_torsions(variants["monomer_0_1i"])
        planar = (5, 6, 14)
        assert all(np.cos(np.radians(base[k])) == pytest.approx(-1.0,
                                                                abs=1e-3)
                   for k in planar)
        confs = _conformers(variants)
        assert confs
        for entry in confs.values():
            torsions = _backbone_torsions(entry)
            assert len(entry["conformer"]["torsions"]) == len(torsions) - 3
            for k in planar:
                assert np.cos(np.radians(torsions[k] - base[k])) == \
                    pytest.approx(1.0)

    def test_aromatic_repeat_unit_gets_a_library(self, tmp_path, caplog):
        """Bisphenol-A polycarbonate has no sp3-sp3 backbone bond: its
        aryl-O and aryl-C bonds are sampled, and with trans carbonate
        junctions its chains still grow (a rigid unit made them helices
        that ran into themselves)."""
        data = _build(tmp_path, PC).data
        assert len(_conformers(data["variants"])) >= 4
        assert "DETERMINISTIC" not in caplog.text

    def test_switched_off(self, tmp_path):
        for k, config in enumerate(({"sample_backbone_torsions": False},
                                    {"use_mc_chain_growth": False})):
            variants = _build(tmp_path, PE, name=f"pe{k}",
                              **config).data["variants"]
            assert not any(v.get("conformer_of") for v in variants.values())

    def test_ring_topology_has_no_library(self, tmp_path):
        poly = Polymer(chain_num=1, sequence=PE, topology="ring")
        data = GeometryBuilder(System(out=str(tmp_path)), "ring", GeometryConfig(
            use_mc_chain_growth=True, rng_seed=1)).build([poly]).data
        assert not any(v.get("conformer_of") for v in data["variants"].values())

    def test_crowded_crankshaft_library_is_dropped(self, tmp_path):
        """Polyisobutylene's gauche conformers never fit in a chain, and its
        all-trans conformer is a crankshaft: the library is dropped (pilot
        chain)."""
        data = _build(tmp_path, PIB, chains=1).data
        assert not _conformers(data["variants"])

    def test_pmma_junctions_stay_free(self, tmp_path):
        """PMMA keeps its library (with its neighbours as caps, its CH2
        opens to about 122 deg and gauche units fit), but its pilot chains
        grow less often with rotational-isomeric junction torsions than
        with uniform ones: its junctions stay free."""
        data = _build(tmp_path, PMMA, chains=1).data
        assert _conformers(data["variants"])
        assert {j["kind"] for j in data["chains"][0]["junction_torsions"]} \
            == {"free"}

    def test_reproducible(self, tmp_path):
        a = _build(tmp_path / "a", PE, tacticity="syndiotactic").data
        b = _build(tmp_path / "b", PE, tacticity="syndiotactic").data
        assert a["chains"] == b["chains"]
        assert a["variants"] == b["variants"]


class TestGrowthWithAlternatives:
    def _templates(self, tmp_path):
        builder = GeometryBuilder(System(out=str(tmp_path)), "pe",
                                  GeometryConfig(use_mc_chain_growth=True,
                                                 rng_seed=3))
        data = builder.build([Polymer(chain_num=1, sequence=PE)]).data
        variants = data["variants"]
        names = [variant_root(variants, p["variant"]).replace("_T1", "")
                 for p in data["chains"][0]["placements"]]
        names = names[:1] + ["monomer_0_1i"] * 40 + names[-1:]
        templates = [builder._template_from_variant(n, variants[n])
                     for n in names]
        return builder, names, variants, templates

    def _grow(self, templates, seed, **kwargs):
        mc = ChainGrowthMC(CollisionDetector(((-300.0, 300.0),) * 3),
                           10000, rng=np.random.default_rng(seed))
        return mc.grow_chain_from_templates(templates, **kwargs)

    def test_without_alternatives_unchanged(self, tmp_path):
        _, _, _, templates = self._templates(tmp_path)
        a = self._grow(templates, 5)
        b = self._grow(templates, 5, alternatives=None)
        assert all(np.allclose(p.world_coords, q.world_coords)
                   for p, q in zip(a, b))

    def test_draws_conformers_by_weight(self, tmp_path):
        builder, names, variants, templates = self._templates(tmp_path)
        alternatives = builder._conformer_alternatives(names, variants)
        assert alternatives[0] is None and alternatives[-1] is None
        use = Counter()
        for seed in range(4):
            placed = self._grow(templates, seed, alternatives=alternatives)
            for p in placed[1:-1]:
                use[variants[p.template.monomer_name]["conformer"]
                    ["torsions"][0]] += 1
        total = sum(use.values())
        assert use[180.0] / total == pytest.approx(0.5, abs=0.12)
        assert use[60.0] / total == pytest.approx(0.25, abs=0.1)
        assert use[-60.0] / total == pytest.approx(0.25, abs=0.1)


def _lt_rows(path):
    """{atom id: (type, charge, xyz)} of a .lt file's Data Atoms block."""
    rows = {}
    for m in re.finditer(r"\$atom:(\w+) \$mol:\.\.\. (\S+) (\S+)\s+(\S+)\s+"
                         r"(\S+)\s+(\S+)", Path(path).read_text()):
        rows[m.group(1)] = (m.group(2), float(m.group(3)),
                            np.array([float(x) for x in m.group(4, 5, 6)]))
    return rows


class TestTypingConformers:
    """Stage 2: conformer variants share their base variant's types."""

    @pytest.mark.parametrize("ff", ["gaff2", "oplsaa"])
    def test_conformers_written_with_base_types(self, tmp_path, ff):
        """Every conformer of a repeat unit a chain uses gets a file (in-box
        regrowth may switch a position to any of them)."""
        geom = _build(tmp_path, PE)
        typer = UnitTyper(geom.dir, ff)
        library = typer.type()
        build = Path(geom.dir).parent / "build" / ff
        variants = typer.geometry["variants"]
        used = {p["variant"] for c in typer.geometry["chains"]
                for p in c["placements"]}
        written = {p.stem for p in build.glob("monomer_*.lt")}
        conformer_files = {n for n in written
                           if variants[n].get("conformer_of")}
        assert conformer_files == {n for n, v in variants.items()
                                   if v.get("conformer_of")}
        assert {n for n in used if variants[n].get("conformer_of")} \
            <= conformer_files
        base = _lt_rows(build / "monomer_0_1i.lt")
        for name in conformer_files:
            rows = _lt_rows(build / f"{name}.lt")
            assert {k: v[:2] for k, v in rows.items()} == \
                {k: v[:2] for k, v in base.items()}
            xyz = np.array([rows[f"{a['element']}{i + 1}"][2]
                            for i, a in enumerate(variants[name]["atoms"])])
            assert np.allclose(xyz, [a["coords"]
                                     for a in variants[name]["atoms"]],
                               atol=1e-3)
        for k in (1, 2):
            text = (build / f"poly_{k}.lt").read_text()
            names = re.findall(r"monomer\[\d+\] = new (\w+)", text)
            assert names == [p["variant"] for p in
                             typer.geometry["chains"][k - 1]["placements"]]
            total = sum(_lt_rows(build / f"{n}.lt")[aid][1]
                        for n in names for aid in _lt_rows(build / f"{n}.lt"))
            assert abs(total) < 1e-6
        library.validate(build)

    def test_split_position_uses_its_types_and_conformer(self, tmp_path):
        """An OH end makes the last middle position's GAFF types differ:
        it gets <name>_p<pos>_c<k> files with that position's types and
        the conformer's coordinates."""
        geom = _build(tmp_path, ["CC[*]"] + ["[*]CC[*]"] * 4 + ["[*]O"])
        typer = UnitTyper(geom.dir, "gaff2")
        typer.type()
        build = Path(geom.dir).parent / "build" / "gaff2"
        chain_mol = mol_from_mapped_smiles(
            geom.data["chain_graphs"]["model_0"]["smiles_mapped"])
        SMARTSTyper("gaff2", verbose=False).assign_atom_types(chain_mol)
        ref = {a.GetAtomMapNum(): a.GetProp("AtomType").split(":")[-1]
               for a in chain_mol.GetAtoms()}
        variants = typer.geometry["variants"]
        split_names = []
        for chain in typer.geometry["chains"]:
            for p in chain["placements"]:
                name = p["variant"]
                rows = _lt_rows(build / f"{name}.lt")
                for i, a in enumerate(variants[name]["atoms"]):
                    assert rows[f"{a['element']}{i + 1}"][0].split(":")[-1] \
                        == ref[a["map_num"]]
                if re.search(r"_p\d+_c\d+", name):
                    split_names.append(name)
        assert split_names
        geometry = json.loads(Path(geom.json_path).read_text())["variants"]
        for name in split_names:
            k = conformer_index(variants, name)
            twin = "monomer_0_1i_c%d" % k + ("_T1" if name.endswith("_T1")
                                             else "")
            assert np.allclose([a["coords"] for a in variants[name]["atoms"]],
                               [a["coords"] for a in geometry[twin]["atoms"]])


def _has_openff():
    if importlib.util.find_spec("openff") is None:
        return False
    return importlib.util.find_spec("openff.toolkit") is not None


@pytest.mark.skipif(not _has_openff(), reason="openff-toolkit not installed")
def test_openff_writes_conformer_files(tmp_path):
    geom = _build(tmp_path, PEO, chains=1)
    typer = UnitTyper(geom.dir, "openff",
                      typer_options={"charge_method": "gasteiger"})
    library = typer.type()
    build = Path(geom.dir).parent / "build" / "openff"
    variants = typer.geometry["variants"]
    text = (build / "poly_1.lt").read_text()
    names = re.findall(r"monomer\[\d+\] = new (\w+)", text)
    used = [n for n in names if conformer_index(variants, n) is not None]
    assert used
    for name in used:
        path = build / f"{name}.lt"
        assert path.is_file()
        root = name.split("_c")[0]
        base = path.read_text().replace(name, root)
        # same terms and charges as the base file; only coordinates differ
        strip = re.compile(r"\s+-?\d+\.\d{3}\s+-?\d+\.\d{3}\s+-?\d+\.\d{3}$",
                           re.M)
        reference = (build / f"{root}{'_T1' if name.endswith('_T1') else ''}"
                     ".lt").read_text().replace(
            f"{root}_T1" if name.endswith("_T1") else root, root)
        assert strip.sub("", base) == strip.sub("", reference)
    library.validate(build)
