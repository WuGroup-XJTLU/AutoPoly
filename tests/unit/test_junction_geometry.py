"""
Junction geometry of stage-1 chains.

Regression tests for chains whose monomers were joined along a straight
line (deterministic placement) or bent by a sampled "deflection" angle
(MC growth): junction bonds came out collinear with the monomer backbone
(C-C-C up to 180 deg, 2.0-3.1 A junction bonds) or folded back (C-C-C
down to ~30 deg, overlapping atoms), giving LAMMPS dihedral energies of
~1e25 kcal/mol.  Monomers are now joined across chemically oriented
junction bonds (open valences recorded at embedding time) with an
explicit junction torsion and an atom-level overlap test.
"""

import json
from itertools import combinations

import numpy as np
import pytest

from AutoPoly.core.system import System
from AutoPoly.mc.chain_growth import (
    DEFAULT_CONTACT_SCALE,
    VDW_RADII,
    AtomData,
    MonomerTemplate,
    _ChainAtoms,
    dihedral_angle,
    grow_chain_deterministic,
    junction_bond_length,
    junction_transform,
    rotation_matrix_from_axis_angle,
    rotation_matrix_to_axis_angle,
)
from AutoPoly.models.polymer import Polymer
from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
from AutoPoly.pipeline.unit_coords import chain_coordinates

TETRAHEDRAL = np.degrees(np.arccos(-1.0 / 3.0))


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _angle(a, b, c):
    """Angle a-b-c in degrees."""
    u, v = a - b, c - b
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _zigzag_template(name="m"):
    """
    "[*]CC[*]" backbone in the xy plane (all-anti zigzag): two carbons
    1.53 A apart with tetrahedral open valences, plus one side atom on C2
    to fix the torsion reference.
    """
    half = np.radians(TETRAHEDRAL) / 2.0
    c1 = np.zeros(3)
    c2 = np.array([1.53, 0.0, 0.0])
    # bond C1->C2 along +x; open valences at the tetrahedral angle, anti
    left = np.array([-np.cos(np.pi - 2 * half), np.sin(np.pi - 2 * half), 0])
    right = -left
    atoms = [
        AtomData("C1", "C", c1, "", 0.0),
        AtomData("C2", "C", c2, "", 0.0),
        AtomData("H3", "H", c2 + 1.09 * np.array([0.3, 0.5, 0.81]), "", 0.0),
    ]
    return MonomerTemplate(
        lt_file="", monomer_name=name, monomer_type="middle", atoms=atoms,
        left_conn_coords=c1, right_conn_coords=c2,
        left_conn_id="C1", right_conn_id="C2",
        bonds=[(0, 1), (1, 2)], left_index=0, right_index=1,
        left_valence=left, right_valence=right,
    )


def _chain_graph(chain, variants):
    """Elements, coordinates, bonds and junction bonds of one built chain."""
    elements, coords = chain_coordinates(chain["placements"], variants)
    bonds, junctions = [], []
    offset, prev_right = 0, None
    for placement in chain["placements"]:
        variant = variants[placement["variant"]]
        bonds += [(offset + i, offset + j) for i, j in variant["bonds"]]
        conn = variant["connection_atoms"]
        if prev_right is not None:
            junctions.append((prev_right, offset + conn["left"]))
        else:
            first_left = offset + conn["left"]
        prev_right = offset + conn["right"]
        offset += len(variant["atoms"])
    if chain.get("topology") == "ring":
        junctions.append((prev_right, first_left))
    return elements, np.asarray(coords), bonds + junctions, junctions


def _build(tmp_path, sequence, mc, chains=2, tacticity="syndiotactic",
           topology="linear"):
    config = GeometryConfig(use_mc_chain_growth=mc, rng_seed=5,
                            conformer_seed=3)
    poly = Polymer(chain_num=chains, sequence=sequence, tacticity=tacticity,
                   topology=topology)
    result = GeometryBuilder(
        System(out=str(tmp_path / "out")), "junction", config
    ).build([poly])
    return json.loads(result.json_path.read_text())


PE = ["CC[*]"] + ["[*]CC[*]"] * 10 + ["[*]CC"]
PEO = ["CCO[*]"] + ["[*]CCO[*]"] * 8 + ["[*]CCO"]
PS = (["CC(c1ccccc1)[*]"] + ["[*]CC([*])c1ccccc1"] * 6
      + ["[*]CC(c1ccccc1)"])
# deterministic placement found no overlap-free junction torsion among
# (180, +-60, +-120, 0): neighbouring ester O 1.44 A apart
PMMA = (["CC(C)(C(=O)OC)[*]"] + ["[*]CC(C)(C(=O)OC)[*]"] * 6
        + ["[*]CC(C)C(=O)OC"])


# ----------------------------------------------------------------------
# Transform primitives
# ----------------------------------------------------------------------
class TestRotationMatrixToAxisAngle:
    @pytest.mark.parametrize("axis", [
        [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0],
        [0.3, -0.5, 0.81], [-0.2, 0.9, -0.4],
    ])
    def test_half_turn_round_trip(self, axis):
        """180 deg rotations used to return a coordinate axis instead."""
        axis = np.asarray(axis) / np.linalg.norm(axis)
        R = rotation_matrix_from_axis_angle(axis, np.pi)
        angle, ax, ay, az = rotation_matrix_to_axis_angle(R)
        assert angle == pytest.approx(180.0)
        back = rotation_matrix_from_axis_angle(np.array([ax, ay, az]),
                                               np.radians(angle))
        assert np.allclose(back, R, atol=1e-9)


class TestJunctionTransform:
    @pytest.mark.parametrize("torsion_deg", [180.0, 60.0, -60.0, 15.0,
                                             -135.0])
    def test_bond_length_angles_and_torsion(self, torsion_deg):
        prev, cur = _zigzag_template("a"), _zigzag_template("b")
        R, t = junction_transform(prev, np.eye(3), np.zeros(3), cur,
                                  np.radians(torsion_deg))
        a, b = prev.atoms[0].coords, prev.atoms[1].coords
        c = R @ cur.atoms[0].coords + t
        d = R @ cur.atoms[1].coords + t

        assert np.linalg.norm(c - b) == pytest.approx(
            junction_bond_length("C", "C"))
        assert _angle(a, b, c) == pytest.approx(TETRAHEDRAL, abs=1e-6)
        assert _angle(b, c, d) == pytest.approx(TETRAHEDRAL, abs=1e-6)
        torsion = np.degrees(dihedral_angle(a, b, c, d))
        assert (torsion - torsion_deg + 180.0) % 360.0 - 180.0 == (
            pytest.approx(0.0, abs=1e-6))

    def test_proper_rotation(self):
        prev, cur = _zigzag_template("a"), _zigzag_template("b")
        R, _ = junction_transform(prev, np.eye(3), np.zeros(3), cur, 1.0)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)

    def test_deterministic_chain_is_all_anti(self):
        templates = [_zigzag_template(str(i)) for i in range(6)]
        transforms = grow_chain_deterministic(templates)
        backbone = [R @ tpl.atoms[k].coords + t
                    for tpl, (R, t) in zip(templates, transforms)
                    for k in (0, 1)]
        for i in range(len(backbone) - 2):
            assert _angle(*backbone[i:i + 3]) == pytest.approx(
                TETRAHEDRAL, abs=1e-6)
        for i in range(len(backbone) - 3):
            assert abs(np.degrees(dihedral_angle(*backbone[i:i + 4]))) == (
                pytest.approx(180.0, abs=1e-6))


class TestChainAtomsOverlap:
    def test_junction_neighbors_exempt_but_others_checked(self):
        prev, cur = _zigzag_template("a"), _zigzag_template("b")
        chain = _ChainAtoms()
        chain.add(prev, prev.get_all_coords())
        R, t = junction_transform(prev, np.eye(3), np.zeros(3), cur, np.pi)
        world = cur.get_all_coords() @ R.T + t
        # bonded (1-2) and 1-3 pairs across the junction are exempt
        assert chain.worst_overlap(cur, world, (1, 0)) >= 1.0
        # a monomer stacked onto the chain's atoms overlaps
        assert chain.worst_overlap(cur, prev.get_all_coords() + 0.1) < 1.0
        chain.add(cur, world, (1, 0))
        chain.pop()
        assert len(chain.coords) == len(prev.atoms)


# ----------------------------------------------------------------------
# Built chains (GeometryBuilder)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("sequence", [PE, PEO, PMMA],
                         ids=["pe", "peo", "pmma"])
@pytest.mark.parametrize("mc", [False, True], ids=["det", "mc"])
class TestBuiltChainJunctions:
    def test_junction_bonds_angles_and_contacts(self, tmp_path, sequence, mc):
        data = _build(tmp_path, sequence, mc)
        for chain in data["chains"]:
            el, X, bonds, junctions = _chain_graph(chain, data["variants"])
            neighbors = {i: set() for i in range(len(X))}
            for i, j in bonds:
                neighbors[i].add(j)
                neighbors[j].add(i)

            for b, c in junctions:
                length = np.linalg.norm(X[c] - X[b])
                assert length == pytest.approx(
                    junction_bond_length(el[b], el[c]), abs=1e-3)
                # every angle at a junction atom is near tetrahedral
                # (all-sp3 backbones), never collinear or folded back; a
                # CH2 between two quaternary carbons opens to about
                # 122 deg (PMMA)
                for center, other in ((b, c), (c, b)):
                    for nb in neighbors[center] - {other}:
                        assert 100.0 < _angle(X[nb], X[center], X[other]) \
                            < 125.0

            # no overlapping atoms beyond 1-3 neighbors
            close = set()
            for i in neighbors:
                close |= {(i, j) for j in neighbors[i]}
                close |= {(i, k) for j in neighbors[i] for k in neighbors[j]}
            for i, j in combinations(range(len(X)), 2):
                if (i, j) not in close:
                    assert np.linalg.norm(X[i] - X[j]) > 1.5, (i, j)


# Rings are written like linear chains; every position is built from the
# middle variant.
RING_PE = PE
RING_PS = PS
RING_PMMA = PMMA
RING_NYLON6 = (["CC(=O)CCCCCN[*]"] + ["[*]C(=O)CCCCCN[*]"]
               + ["[*]C(=O)CCCCCNC"])


class TestRingClosure:
    """
    Rings used to be monomers on a circle of radius offset * n / (2 pi):
    junction bonds of 2.5-3.5 A, and polystyrene, PMMA and nylon-6 rings
    with atoms 0.2-0.6 A apart, which stage 3 refused at every size.
    """

    @pytest.mark.parametrize("sequence", [RING_PE, RING_PS, RING_PMMA,
                                          RING_NYLON6],
                             ids=["pe12", "ps8", "pmma8", "nylon6x3"])
    def test_junctions_close_without_overlaps(self, tmp_path, sequence):
        from AutoPoly.packing.chain_regrowth import intrachain_contacts

        data = _build(tmp_path, sequence, mc=True, topology="ring")
        for chain in data["chains"]:
            el, X, bonds, junctions = _chain_graph(chain, data["variants"])
            assert len(junctions) == len(sequence)   # closing bond included
            for b, c in junctions:
                assert np.linalg.norm(X[c] - X[b]) == pytest.approx(
                    junction_bond_length(el[b], el[c]), abs=0.15)
            # stage 3's self-overlap test (1-4 pairs 1.3 A, others 1.2 A)
            n_bad, closest = intrachain_contacts(X, bonds, 1.2, cutoff14=1.3)
            assert n_bad == 0, closest

    def test_large_ring_junctions_are_relaxed(self, tmp_path):
        """Six or more monomers: open valences close to the junction bonds."""
        data = _build(tmp_path, ["CC[*]"] + ["[*]CC[*]"] * 18 + ["[*]CC"],
                      mc=True, chains=1, topology="ring")
        chain = data["chains"][0]
        el, X, bonds, junctions = _chain_graph(chain, data["variants"])
        neighbors = {i: set() for i in range(len(X))}
        for i, j in bonds:
            neighbors[i].add(j)
            neighbors[j].add(i)
        angles = [_angle(X[nb], X[center], X[other])
                  for b, c in junctions
                  for center, other in ((b, c), (c, b))
                  for nb in neighbors[center] - {other}
                  if el[nb] == "C"]
        assert 100.0 < min(angles) and max(angles) < 125.0
        assert np.mean(angles) == pytest.approx(TETRAHEDRAL, abs=5.0)

    def test_ring_closure_is_deterministic(self, tmp_path):
        a = _build(tmp_path / "a", RING_PS, mc=True, chains=1,
                   topology="ring")
        b = _build(tmp_path / "b", RING_PS, mc=True, chains=1,
                   topology="ring")
        assert a["chains"] == b["chains"]


class TestBuiltChainShape:
    def test_mc_vinyl_chains_coil(self, tmp_path):
        """
        Vinyl monomers (two backbone atoms) with an all-anti backbone put
        consecutive junction bonds parallel: MC chains were straight
        crankshafts whatever their junction torsions.
        """
        sequence = ["CC[*]"] + ["[*]CC[*]"] * 28 + ["[*]CC"]
        data = _build(tmp_path, sequence, mc=True, chains=4)
        e2e = []
        for chain in data["chains"]:
            el, X, _, junctions = _chain_graph(chain, data["variants"])
            bond_dirs = [(X[c] - X[b]) / np.linalg.norm(X[c] - X[b])
                         for b, c in junctions]
            turns = [np.degrees(np.arccos(np.clip(np.dot(u, v), -1, 1)))
                     for u, v in zip(bond_dirs, bond_dirs[1:])]
            assert np.mean(turns) > 15.0
            heavy = [i for i, e in enumerate(el) if e != "H"]
            e2e.append(np.linalg.norm(X[heavy[-1]] - X[heavy[0]]))
        # all-anti C60 zigzag: 59 bonds x 1.53 A x sin(109.5/2) = 74 A
        extended = 59 * 1.53 * np.sin(np.radians(TETRAHEDRAL) / 2)
        assert np.mean(e2e) < 0.8 * extended
        assert np.std(e2e) > 1.0

    def test_side_groups_do_not_overlap(self, tmp_path):
        data = _build(tmp_path, PS, mc=True)
        for chain in data["chains"]:
            el, X, bonds, _ = _chain_graph(chain, data["variants"])
            heavy = [i for i, e in enumerate(el) if e != "H"]
            neighbors = {i: set() for i in range(len(X))}
            for i, j in bonds:
                neighbors[i].add(j)
                neighbors[j].add(i)
            for i, j in combinations(heavy, 2):
                if j in neighbors[i] or neighbors[i] & neighbors[j]:
                    continue
                assert np.linalg.norm(X[i] - X[j]) > 2.2, (i, j)


class TestMonomerConformers:
    """Anti backbone torsions must not make a monomer's atoms overlap."""

    @pytest.mark.parametrize("sequence", [
        # bisphenol-A polycarbonate: anti aryl-C(CH3)2 torsions put a ring
        # H 0.52 A from a methyl H
        ["C[*]"] + ["[*]Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC(=O)[*]"] * 3
        + ["[*]OC"],
        ["C[*]"] + ["[*]Oc1ccc(cc1)S(=O)(=O)c1ccc(cc1)[*]"] * 3 + ["[*]OC"],
        ["C[*]"] + ["[*]OCCOC(=O)c1ccc(cc1)C(=O)[*]"] * 3 + ["[*]OC"],
        PS,
    ], ids=["pc", "psu", "pet", "ps"])
    def test_variants_have_no_internal_overlaps(self, tmp_path, sequence):
        data = _build(tmp_path, sequence, mc=False)
        for name, variant in data["variants"].items():
            el = [a["element"] for a in variant["atoms"]]
            X = np.array([a["coords"] for a in variant["atoms"]])
            n = len(el)
            topo = np.full((n, n), 99)
            np.fill_diagonal(topo, 0)
            for i, j in variant["bonds"]:
                topo[i, j] = topo[j, i] = 1
            for k in range(n):          # Floyd-Warshall: bond distances
                topo = np.minimum(topo, topo[:, [k]] + topo[[k], :])
            for i, j in combinations(range(n), 2):
                if topo[i, j] < 3:
                    continue
                contact = DEFAULT_CONTACT_SCALE * (
                    VDW_RADII[el[i]] + VDW_RADII[el[j]])
                assert np.linalg.norm(X[i] - X[j]) >= contact, \
                    (name, el[i] + str(i + 1), el[j] + str(j + 1))


class TestOpenValenceRecord:
    def test_open_valences_stored_and_mirrored(self, tmp_path):
        data = _build(tmp_path, PE, mc=False)
        variants = data["variants"]
        middle = next(v for v in variants.values()
                      if v["variant_type"] == "middle"
                      and v["t1_variant_of"] is None)
        mirror = next(v for v in variants.values()
                      if v["t1_variant_of"] is not None
                      and v["variant_type"] == "middle")
        for side in ("left", "right"):
            vec = np.asarray(middle["open_valence"][side])
            assert np.linalg.norm(vec) == pytest.approx(1.0)
            assert np.allclose(mirror["open_valence"][side],
                               vec * [1.0, 1.0, -1.0])
            # tetrahedral against the backbone bond at that atom
            conn = middle["connection_atoms"]
            here, there = ((conn["left"], conn["right"]) if side == "left"
                           else (conn["right"], conn["left"]))
            xyz = np.asarray([a["coords"] for a in middle["atoms"]])
            assert _angle(xyz[here] + vec, xyz[here], xyz[there]) == (
                pytest.approx(TETRAHEDRAL, abs=8.0))
        ends = {v["variant_type"]: v["open_valence"] for v in variants.values()
                if v["variant_type"] in ("first", "last")}
        assert ends["first"]["left"] is None
        assert ends["last"]["right"] is None

    @pytest.mark.parametrize("sequence,largest",
                             [(PE, 116.5), (PEO, 118.0), (PMMA, 125.0)],
                             ids=["pe", "peo", "pmma"])
    def test_open_valences_from_relaxed_fragments(self, tmp_path, sequence,
                                                  largest):
        """
        Every open valence makes a near-tetrahedral angle with each heavy
        neighbour of its (sp3) connection atom.  The capped fragments are
        relaxed with MMFF94: raw ETKDG angles reached 117.7 deg (PE) and
        124 deg at PEO junctions, varying with the RDKit release.  The CH2
        of PMMA, between two quaternary carbons, opens to about 122 deg.
        """
        variants = _build(tmp_path, sequence, mc=False)["variants"]
        angles = []
        for v in variants.values():
            for side, vec in (v["open_valence"] or {}).items():
                if vec is None:
                    continue
                here = v["connection_atoms"][side]
                xyz = np.asarray([a["coords"] for a in v["atoms"]])
                for i, j in v["bonds"]:
                    if here in (i, j):
                        nb = j if i == here else i
                        if v["atoms"][nb]["element"] != "H":
                            angles.append(_angle(xyz[here] + np.asarray(vec),
                                                 xyz[here], xyz[nb]))
        assert angles
        assert 105.0 < min(angles) and max(angles) < largest, angles
