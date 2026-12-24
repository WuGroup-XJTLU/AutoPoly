#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Geometry Builder — Stage 1 of the AutoPoly three-stage pipeline.

Force-field-agnostic coordinate generation. Consumes Polymer/Molecule
models and produces a single ``geometry.json`` artifact:

    models ──▶ GeometryBuilder ──▶ <system out>/<name>/geometry/geometry.json

The artifact stores:
- one chain graph per distinct polymer model (mapped SMILES + atom count),
- one entry per unique monomer variant (atoms with chain atom-map numbers,
  bonds, connection atoms, coordinates; plus mirrored _T1 stereochemistry
  variants, and for MC chain growth the backbone conformers of middle
  variants, "<name>_c<k>" with "conformer_of" and "conformer"),
- one entry per built chain with per-monomer placements (rotation +
  translation), either from MC self-avoiding chain growth, deterministic
  fallback, or ring closure,
- small molecules with embedded conformers,
- (format_version 2) an ``inorganic`` list: one entry per inorganic
  component (built-in substrate slab, nanoparticle species) holding the
  force-field-agnostic AtomicStructure (elements, coordinates, cell/PBC,
  bonds with image shifts, chemical roles, surface sites, descriptors,
  provenance) plus the component's identity/placement request (material,
  phase, surface, count, motion, requested inorganic force field).

Artifacts without inorganic components are still written as
format_version 1 (unchanged); readers accept versions 1 and 2.

Atom-map numbers are the join key to stage 2 (UnitTyper): every variant
atom carries the map number of its atom in the full chain graph, so types
and charges assigned on the whole chain transfer by lookup, never by
geometric inference.

Created on 2026-07-30
@author: zwu
"""
import json
import zlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from ..core.system import logger
from ..core.exceptions import GenerationError
from ..mc import (
    AtomData,
    CollisionDetector,
    ChainGrowthMC,
    MonomerTemplate,
    calculate_box_size,
)
from ..mc.chain_growth import (
    DEFAULT_CONTACT_SCALE,
    VDW_RADII,
    _ChainAtoms,
    grow_chain_deterministic,
    junction_ready,
    junction_transform,
    ring_transforms,
    rotation_matrix_to_axis_angle,
)
from ..mc.junction_torsions import FREE, JunctionTorsion
from .backbone_conformers import backbone_path, conformer_library
from ..monomers.monomer_generator import (
    CAP_PROP,
    GEOM_MAP_PROP,
    LEFT_CONN_MAP,
    RIGHT_CONN_MAP,
    BackboneAligner,
    ChainBuilder,
    ChainSplitter,
    ConformerGenerator,
    compute_lt_atom_order,
)

GEOMETRY_FORMAT_VERSION = 2
#: Version written when no inorganic section is present (legacy layout).
GEOMETRY_FORMAT_VERSION_ORGANIC = 1
GEOMETRY_DIRNAME = "geometry"
GEOMETRY_FILENAME = "geometry.json"

# Base for per-atom chain map numbers. Must stay clear of the marker ranges
# used in monomer_generator (1/2 connection, 100+ inter-bond, 10000+ charges,
# 20000+ cap H). SMILES atom maps handle 7-digit numbers fine.
GEOM_MAP_BASE = 1_000_000

# Retry budget for MC chain growth before deterministic fallback
MAX_CHAIN_RETRIES = 5

# Atom property (JSON list of unit vectors) carrying the open valences of a
# connection atom -- the directions of the bonds cut at its "[*]" -- from
# the capped fragment embedding through to geometry.json.
OPEN_VALENCE_PROP = "_geom_open_valence"


def _double_partner(atom: Chem.Atom, elements=None) -> Optional[Chem.Atom]:
    """Neighbour double-bonded to ``atom`` (element in ``elements``), or None."""
    for bond in atom.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            other = bond.GetOtherAtom(atom)
            if elements is None or other.GetSymbol() in elements:
                return other
    return None


def _carbonyl_pair(b: Chem.Atom, c: Chem.Atom
                   ) -> Optional[Tuple[Chem.Atom, Chem.Atom]]:
    """
    (carbonyl atom, its O/S) when the bond b-c joins a non-aromatic
    carbonyl / thiocarbonyl carbon to a non-aromatic N, O or S without a
    double bond (amide, ester, urethane, carbonate, thioester), else None.
    """
    for k_atom, h_atom in ((b, c), (c, b)):
        if k_atom.GetSymbol() != "C" or k_atom.GetIsAromatic():
            continue
        partner = _double_partner(k_atom, ("O", "S"))
        if (partner is not None and h_atom.GetSymbol() in ("N", "O", "S")
                and not h_atom.GetIsAromatic()
                and _double_partner(h_atom) is None):
            return k_atom, partner
    return None


def bond_kind(bond: Optional[Chem.Bond], b: Chem.Atom, c: Chem.Atom) -> str:
    """
    Torsion class of a backbone bond b-c of the whole-chain molecule:

    - "fixed": not a single bond, or in a ring;
    - "planar": amide, ester, urethane, carbonate, thioester (see
      _carbonyl_pair);
    - "conjugated": two non-aromatic atoms that each carry a double bond;
    - "ris": two sp3 atoms;
    - "free": any other single bond (aryl-X, sp2-sp3, ...).
    """
    if (bond is None or bond.GetBondType() != Chem.BondType.SINGLE
            or bond.IsInRing()):
        return "fixed"
    if _carbonyl_pair(b, c) is not None:
        return "planar"
    if not (b.GetIsAromatic() or c.GetIsAromatic()) and \
            _double_partner(b) is not None and _double_partner(c) is not None:
        return "conjugated"
    sp3 = Chem.rdchem.HybridizationType.SP3
    if b.GetHybridization() == sp3 and c.GetHybridization() == sp3:
        return "ris"
    return "free"


def classify_junction(bond: Optional[Chem.Bond], a: Optional[Chem.Atom],
                      b: Chem.Atom, c: Chem.Atom, d: Optional[Chem.Atom],
                      atoms: Optional[Tuple[int, int]] = None
                      ) -> JunctionTorsion:
    """
    Torsion distribution of the junction bond B-C (see
    mc.junction_torsions and bond_kind), from the whole-chain molecule.

    ``bond`` is the chain bond between the two repeat units; ``a``-``b``
    and ``c``-``d`` are atoms of the chain at the positions of the variants
    the junction uses (a deduplicated variant stands for chemically
    identical positions), so only the bond between ``a`` and ``b`` (and
    ``c``, ``d``) and per-atom properties are used across them.  ``a`` and
    ``d`` (the torsion reference atoms) may be None: the junction is then
    free.  ``atoms`` are the variant indices of the reference atoms.

    - planar: the backbone atoms on either side are anti (180 deg), or
      syn when the reference atom on the carbonyl side is the carbonyl O/S
      itself (end units without a backbone path);
    - conjugated (s-trans): the double-bond partners anti, i.e. 180 deg
      plus 180 deg for each reference atom that is not its atom's partner;
    - ris: rotational-isomeric states;
    - fixed and free bonds: free (uniform).
    """
    kind = bond_kind(bond, b, c)
    if kind in ("fixed", "free") or a is None or d is None:
        return FREE
    if kind == "ris":
        return JunctionTorsion.ris(atoms)
    if kind == "planar":
        k_atom, partner = _carbonyl_pair(b, c)
        ref = a if k_atom.GetIdx() == b.GetIdx() else d
        syn = ref.GetIdx() == partner.GetIdx()
        return JunctionTorsion.planar(180.0 + 180.0 * syn, atoms)
    flips = ((a.GetIdx() != _double_partner(b).GetIdx())
             + (d.GetIdx() != _double_partner(c).GetIdx()))
    return JunctionTorsion.conjugated(180.0 + 180.0 * flips, atoms)


class _CappedConformerGenerator(ConformerGenerator):
    """
    ETKDG embedding of a chain fragment with its cut bonds capped.

    ChainSplitter embeds each monomer fragment after removing the "[*]"
    dummies, leaving each connection atom with a vacant valence that the
    embedding ignores: the connection atom often came out flattened (its
    three remaining bonds nearly coplanar), and nothing recorded where the
    removed bond pointed.  Here every open valence of a connection atom
    (atoms carrying the LEFT/RIGHT connection map numbers) is capped with a
    stand-in for the neighboring monomer's backbone atom -- that atom
    (CAP_PROP) with its other heavy neighbors over non-ring bonds, each
    saturated with hydrogens: an ethyl group for a CH2 of polyethylene, a
    tert-butyl group for the quaternary carbon of PMMA, an acetyl group for
    a carbonyl carbon (so an amide N is planar), SiMe2OH at a siloxane O, a
    vinyl group in a polyene; ring neighbors are left out (a phenyl
    substituent becomes a methyl group), and a methyl group is used where
    MMFF94 has no parameters for the capped fragment -- for the embedding,
    so the connection atom gets its proper
    tetrahedral/trigonal geometry and the side groups are embedded away
    from the neighbor; the caps are then dropped again and the cap
    directions kept as the atom property OPEN_VALENCE_PROP.

    The fragment's backbone torsions (single, non-ring bonds on the path
    between the caps; for a chain end, from its cap to the chain-end atom)
    are set to anti (180 deg).  Otherwise each variant kept the random ETKDG
    backbone torsion between its two open valences -- often near eclipsed
    -- and since every copy of a variant repeats it, chains folded back onto
    themselves whatever the junction torsions.

    With ``coil=True`` (MC chain growth) one rotatable backbone torsion is
    set to COIL_TORSION (150 deg) instead when the all-anti backbone leaves
    the two open valences antiparallel -- every vinyl monomer, whose two
    backbone atoms put consecutive junction bonds parallel: a chain of such
    copies is a straight crankshaft whatever its junction torsions, so
    random junction torsions could not coil it.  150 deg turns consecutive
    junction bonds by ~28 deg; gauche (60 deg) coils more but left no room
    for the side groups of PMMA-like monomers (MC growth failed).

    A backbone torsion keeps anti only if that leaves no two atoms of the
    capped fragment (three or more bonds apart) overlapping by the chain
    growth criterion (DEFAULT_CONTACT_SCALE of the van der Waals contact
    distance); otherwise it takes the first overlap-free value of
    BACKBONE_TORSIONS. (In bisphenol A, anti aryl-C(CH3)2 torsions put a
    ring H 0.5 A from a methyl H.)

    Each embedded conformer of the capped fragment is relaxed with MMFF94
    (UFF where MMFF94 has no parameters) before its backbone torsions are
    set: ETKDG alone leaves bond angles several degrees off (C-C-C and
    C-O-C from 104 to 118 deg), the open valences (cap directions) inherit
    those errors, and junction angles followed them -- up to 124 deg at a
    PEO ether O, depending on the RDKit version's embedding.

    Several conformers are embedded; conformers without overlaps are
    preferred, and for a fragment with two connection atoms the one whose
    copies join best is kept (largest atom clearance
    over the junction torsions, joined to itself and to its mirror image as
    in isotactic and syndiotactic chains).  Identical fragments (same atoms,
    bonds, connection marks and cap elements in the same order) are
    embedded once.
    """

    N_CONFORMERS = 8
    SCORE_TORSIONS = tuple(np.radians(np.arange(0.0, 360.0, 15.0)))

    #: Open valences with cosine below this count as antiparallel.
    ANTIPARALLEL_COS = -0.9
    #: Backbone torsion (deg) that breaks an antiparallel (crankshaft) pair.
    COIL_TORSION = 150.0
    #: Backbone torsions (deg) tried in order: anti, then the values
    #: nearest to it, while a value makes atoms of the fragment overlap.
    BACKBONE_TORSIONS = (180.0, 150.0, -150.0, 120.0, -120.0,
                         90.0, -90.0, 60.0, -60.0)

    def __init__(self, random_seed: int = 42, verbose: bool = True,
                 coil: bool = False) -> None:
        super().__init__(random_seed=random_seed, verbose=verbose)
        self.coil = coil
        self._cache: Dict[tuple, Tuple[np.ndarray, Dict[int, list]]] = {}

    def generate_conformer(self, mol: Chem.Mol) -> Chem.Mol:
        sites = []
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() in (LEFT_CONN_MAP, RIGHT_CONN_MAP):
                n_open = atom.GetNumImplicitHs() + atom.GetNumRadicalElectrons()
                if n_open > 0:
                    sites.append((atom.GetIdx(), n_open))
        if not sites:
            return super().generate_conformer(mol)

        key = self._signature(mol)
        if key not in self._cache:
            self._cache[key] = self._embed_capped(mol, sites)
        positions, valences = self._cache[key]

        conf = Chem.Conformer(mol.GetNumAtoms())
        for i, xyz in enumerate(positions):
            conf.SetAtomPosition(i, [float(x) for x in xyz])
        mol.RemoveAllConformers()
        mol.AddConformer(conf, assignId=True)
        for idx, vectors in valences.items():
            mol.GetAtomWithIdx(idx).SetProp(OPEN_VALENCE_PROP,
                                            json.dumps(vectors))
        return mol

    @staticmethod
    def _signature(mol: Chem.Mol) -> tuple:
        """Index-by-index identity of a fragment (atoms, bonds, marks)."""
        atoms = tuple(
            (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsAromatic(),
             a.GetAtomMapNum() if a.GetAtomMapNum() in
             (LEFT_CONN_MAP, RIGHT_CONN_MAP) else 0,
             a.GetNumImplicitHs(), a.GetNumExplicitHs(),
             a.GetNumRadicalElectrons(), int(a.GetChiralTag()),
             a.GetProp(CAP_PROP) if a.HasProp(CAP_PROP) else "")
            for a in mol.GetAtoms()
        )
        bonds = tuple(
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType()),
             int(b.GetStereo()), tuple(b.GetStereoAtoms()))
            for b in mol.GetBonds()
        )
        return atoms, bonds

    #: Cap of an open valence without a recorded neighbor: a methyl group.
    METHYL_CAP = (6, ())

    @classmethod
    def _cap_specs(cls, mol: Chem.Mol, sites: List[Tuple[int, int]]
                   ) -> List[tuple]:
        """
        Cap of each site, (atomic number, ((atomic number, bond order),
        ...)): the neighboring repeat unit's atom across the cut bond with
        its other heavy neighbors over non-ring bonds (CAP_PROP) for a
        single open valence, else a methyl group.
        """
        specs = []
        for idx, n_open in sites:
            atom = mol.GetAtomWithIdx(idx)
            spec = cls.METHYL_CAP
            if atom.HasProp(CAP_PROP) and n_open == 1:
                z, extras = json.loads(atom.GetProp(CAP_PROP))
                spec = (int(z), tuple((int(a), int(o)) for a, o in extras))
            specs.append(spec)
        return specs

    @staticmethod
    def _cap(mol: Chem.Mol, sites: List[Tuple[int, int]], specs: List[tuple]):
        """(capped fragment, [(connection atom, cap atom)]); every cap atom
        is saturated with hydrogens."""
        table = Chem.GetPeriodicTable()
        order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                 3: Chem.BondType.TRIPLE}
        capped = Chem.RWMol(mol)
        caps = []

        def add(parent: int, z: int, bond: int, n_h: int) -> int:
            if n_h < 0:
                raise ValueError(f"no valence left for a cap atom Z={z}")
            new = capped.AddAtom(Chem.Atom(z))
            capped.AddBond(parent, new, order[bond])
            for _ in range(n_h):
                h = capped.AddAtom(Chem.Atom(1))
                capped.AddBond(new, h, Chem.BondType.SINGLE)
            return new

        for (idx, n_open), (z, extras) in zip(sites, specs):
            atom = capped.GetAtomWithIdx(idx)
            atom.SetNumRadicalElectrons(0)
            atom.SetNoImplicit(True)
            for _ in range(n_open):
                used = 1 + sum(o for _, o in extras)
                cap = add(idx, z, 1, table.GetDefaultValence(z) - used)
                for zx, o in extras:
                    add(cap, zx, o, table.GetDefaultValence(zx) - o)
                caps.append((idx, cap))
        capped = capped.GetMol()
        Chem.SanitizeMol(capped)
        return capped, caps

    def _embed_capped(self, mol: Chem.Mol, sites: List[Tuple[int, int]]):
        """(positions of mol's atoms, {conn atom: [open valence vectors]})."""
        n = mol.GetNumAtoms()
        specs = self._cap_specs(mol, sites)
        methyl = [self.METHYL_CAP] * len(sites)
        capped = None
        if specs != methyl:
            # the neighboring atom and its substituents set the angle at
            # the connection atom (Si-O-Si 142 deg in PDMS, against 119 deg
            # for C-O-Si; a planar amide N; 122 deg at the CH2 of PMMA);
            # kept only where MMFF94 covers it, else methyl caps
            try:
                capped, caps = self._cap(mol, sites, specs)
            except Exception:
                capped = None
            if capped is not None \
                    and not AllChem.MMFFHasAllMoleculeParams(capped):
                capped = None
        if capped is None:
            capped, caps = self._cap(mol, sites, methyl)

        params = AllChem.ETKDGv3()
        params.randomSeed = self.random_seed
        conf_ids = list(AllChem.EmbedMultipleConfs(
            capped, self.N_CONFORMERS, params))
        if not conf_ids:
            capped = super().generate_conformer(capped)
            conf_ids = [capped.GetConformer().GetId()]
        self._relax(capped)

        best = None
        for cid in conf_ids:
            self._extend_backbone(capped, caps, cid, coil=self.coil)
            pos = capped.GetConformer(cid).GetPositions()
            valences: Dict[int, list] = {}
            for idx, cap in caps:
                v = pos[cap] - pos[idx]
                valences.setdefault(idx, []).append(
                    [float(x) for x in v / np.linalg.norm(v)])
            clear = self.clearance(capped, pos) >= 1.0
            score = self._self_compatibility(mol, pos[:n], valences)
            if best is None or (clear, score) > (best[0], best[1] + 1e-9):
                best = (clear, score, pos[:n].copy(), valences)
        return best[2], best[3]

    #: Iteration cap of the MMFF94/UFF relaxation (capped fragments
    #: converge well within it).
    RELAX_ITERATIONS = 2000

    @classmethod
    def _relax(cls, capped: Chem.Mol) -> None:
        """
        Relax every conformer of ``capped`` in place with MMFF94, else UFF;
        left as embedded when neither force field covers the fragment.
        """
        if AllChem.MMFFHasAllMoleculeParams(capped):
            AllChem.MMFFOptimizeMoleculeConfs(
                capped, numThreads=1, maxIters=cls.RELAX_ITERATIONS)
        elif AllChem.UFFHasAllMoleculeParams(capped):
            AllChem.UFFOptimizeMoleculeConfs(
                capped, numThreads=1, maxIters=cls.RELAX_ITERATIONS)
        else:
            logger.debug("No MMFF94/UFF parameters for a capped fragment; "
                         "its ETKDG geometry is used unrelaxed")

    @staticmethod
    def clearance(mol: Chem.Mol, pos: np.ndarray) -> float:
        """
        Smallest distance / contact-distance ratio over the atom pairs of
        ``mol`` three or more bonds apart (>= 1.0: no overlap), with the
        contact distance and scale of chain growth's overlap test.
        """
        topo = Chem.GetDistanceMatrix(mol)
        radii = np.array([VDW_RADII.get(a.GetSymbol(), 1.70)
                          for a in mol.GetAtoms()])
        i, j = np.nonzero(np.triu(topo >= 3))
        if len(i) == 0:
            return np.inf
        dist = np.linalg.norm(pos[i] - pos[j], axis=1)
        return float(np.min(
            dist / (DEFAULT_CONTACT_SCALE * (radii[i] + radii[j]))))

    def _self_compatibility(self, mol: Chem.Mol, pos: np.ndarray,
                            valences: Dict[int, list]) -> float:
        """
        How well copies of a two-connection fragment join: the best atom
        clearance (worst_overlap ratio) over the junction torsions, for the
        worse of copy -> copy and copy -> mirror image.  0 for chain ends.
        """
        left = right = None
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == LEFT_CONN_MAP:
                left = atom.GetIdx()
            elif atom.GetAtomMapNum() == RIGHT_CONN_MAP:
                right = atom.GetIdx()
        if left is None or right is None or left == right \
                or left not in valences or right not in valences:
            return 0.0
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                 for b in mol.GetBonds()]
        elements = [a.GetSymbol() for a in mol.GetAtoms()]

        def template(mirror: bool) -> MonomerTemplate:
            flip = np.array([1.0, 1.0, -1.0 if mirror else 1.0])
            atoms = [AtomData(f"{e}{i + 1}", e, pos[i] * flip, "", 0.0)
                     for i, e in enumerate(elements)]
            return MonomerTemplate(
                lt_file="", monomer_name="", monomer_type="middle",
                atoms=atoms, left_conn_coords=None, right_conn_coords=None,
                left_conn_id=None, right_conn_id=None, bonds=bonds,
                left_index=left, right_index=right,
                left_valence=np.asarray(valences[left][0]) * flip,
                right_valence=np.asarray(valences[right][0]) * flip,
            )

        base = template(False)
        scores = []
        for partner in (base, template(True)):
            best = 0.0
            for torsion in self.SCORE_TORSIONS:
                R, t = junction_transform(base, np.eye(3), np.zeros(3),
                                          partner, torsion)
                chain = _ChainAtoms()
                chain.add(base, base.get_all_coords())
                world = partner.get_all_coords() @ R.T + t
                best = max(best, chain.worst_overlap(
                    partner, world, (right, left)))
            scores.append(best)
        return min(scores)

    @classmethod
    def _extend_backbone(cls, capped: Chem.Mol, caps: List[Tuple[int, int]],
                         conf_id: int = -1, coil: bool = False) -> None:
        """
        Set the backbone torsions of a capped fragment to anti (with
        ``coil``, one to COIL_TORSION if the open valences end up
        antiparallel).
        """
        first_cap: Dict[int, int] = {}
        n_caps: Dict[int, int] = {}
        for idx, cap in caps:
            first_cap.setdefault(idx, cap)
            n_caps[idx] = n_caps.get(idx, 0) + 1
        conn = sorted(first_cap)
        if len(conn) >= 2:
            start, end = first_cap[conn[0]], first_cap[conn[-1]]
        elif n_caps[conn[0]] == 1:
            # chain end: from the cap to the chain-end atom (atom 0 of a
            # first fragment), else to the farthest heavy atom
            cap_atoms = {cap for _, cap in caps}
            if conn[0] != 0:
                end = 0
            else:
                dist = Chem.GetDistanceMatrix(capped)[conn[0]]
                heavy = [a.GetIdx() for a in capped.GetAtoms()
                         if a.GetAtomicNum() > 1
                         and a.GetIdx() not in cap_atoms]
                end = max(heavy, key=lambda i: (dist[i], -i))
            if end == conn[0]:
                return
            start = first_cap[conn[0]]
        else:
            return
        path = Chem.GetShortestPath(capped, start, end)
        conf = capped.GetConformer(conf_id)

        def set_torsion(i: int, values) -> None:
            """
            First of ``values`` (then the current torsion) that leaves no
            overlap; if every one does, the one with the most clearance.
            """
            atoms = (path[i - 1], path[i], path[i + 1], path[i + 2])
            current = rdMolTransforms.GetDihedralDeg(conf, *atoms)
            best = None
            for value in (*values, current):
                rdMolTransforms.SetDihedralDeg(conf, *atoms, value)
                clear = cls.clearance(capped, conf.GetPositions())
                if clear >= 1.0:
                    return
                if best is None or clear > best[0] + 1e-9:
                    best = (clear, value)
            rdMolTransforms.SetDihedralDeg(conf, *atoms, best[1])

        rotatable = []
        for i in range(1, len(path) - 2):
            bond = capped.GetBondBetweenAtoms(path[i], path[i + 1])
            if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                continue
            rotatable.append(i)
            set_torsion(i, cls.BACKBONE_TORSIONS)
        if coil and len(conn) >= 2 and rotatable:
            pos = conf.GetPositions()
            v_left = pos[path[0]] - pos[path[1]]
            v_right = pos[path[-1]] - pos[path[-2]]
            cos = np.dot(v_left, v_right) / (
                np.linalg.norm(v_left) * np.linalg.norm(v_right))
            if cos < cls.ANTIPARALLEL_COS:
                i = rotatable[len(rotatable) // 2]
                set_torsion(i, (cls.COIL_TORSION, -cls.COIL_TORSION))


def _conformer_positions(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer(0)
    return np.array([list(conf.GetAtomPosition(i))
                     for i in range(mol.GetNumAtoms())], dtype=float)


def _carry_open_valences(before: Chem.Mol, after: Chem.Mol) -> None:
    """
    Re-express the open-valence vectors stored on ``before`` in the frame
    of ``after`` (the same molecule moved rigidly, e.g. by BackboneAligner):
    the orthogonal map is fitted on all atom positions.
    """
    atoms = [a.GetIdx() for a in before.GetAtoms()
             if a.HasProp(OPEN_VALENCE_PROP)]
    if not atoms or before.GetNumConformers() == 0 \
            or after.GetNumConformers() == 0:
        return
    P = _conformer_positions(before)
    Q = _conformer_positions(after)
    if len(P) >= 2:
        H = (P - P.mean(axis=0)).T @ (Q - Q.mean(axis=0))
        U, _, Vt = np.linalg.svd(H)
        M = Vt.T @ U.T
    else:
        M = np.eye(3)
    for idx in atoms:
        vectors = json.loads(before.GetAtomWithIdx(idx).GetProp(OPEN_VALENCE_PROP))
        moved = [[float(x) for x in M @ np.asarray(v)] for v in vectors]
        after.GetAtomWithIdx(idx).SetProp(OPEN_VALENCE_PROP, json.dumps(moved))


def _open_valence_record(mol: Chem.Mol, variant_type: str, conn_left: int,
                         conn_right: int) -> Optional[Dict[str, Any]]:
    """
    geometry.json ``open_valence`` entry of a variant: {"left": unit vector
    or None, "right": ...} for its real connection atoms; None when the
    variant carries no open-valence data.
    """
    def vectors(idx):
        atom = mol.GetAtomWithIdx(idx)
        if not atom.HasProp(OPEN_VALENCE_PROP):
            return []
        return json.loads(atom.GetProp(OPEN_VALENCE_PROP))

    left = right = None
    if variant_type == "first":
        right = (vectors(conn_right) or [None])[0]
    elif variant_type == "last":
        left = (vectors(conn_left) or [None])[0]
    elif variant_type == "middle":
        if conn_left == conn_right:
            both = vectors(conn_left)
            left = both[0] if len(both) > 0 else None
            right = both[1] if len(both) > 1 else None
        else:
            left = (vectors(conn_left) or [None])[0]
            right = (vectors(conn_right) or [None])[0]
    if left is None and right is None:
        return None
    return {"left": left, "right": right}


def variant_root(variants: Dict[str, Any], name: str) -> str:
    """
    The variant whose chemistry (atoms and map numbers) ``name`` shares:
    follows "t1_variant_of" (mirror images) and "conformer_of" (backbone
    conformers) until neither is set.
    """
    seen = {name}
    while True:
        entry = variants[name]
        parent = entry.get("t1_variant_of") or entry.get("conformer_of")
        if not parent or parent in seen:
            return name
        seen.add(parent)
        name = parent


def conformer_index(variants: Dict[str, Any], name: str) -> Optional[int]:
    """Backbone conformer number k of a "<base>_c<k>[_T1]" variant, else None."""
    entry = variants[name]
    info = entry.get("conformer")
    if info is None and entry.get("t1_variant_of"):
        info = variants[entry["t1_variant_of"]].get("conformer")
    return None if info is None else int(info["index"])


@dataclass
class GeometryConfig:
    """
    Configuration for force-field-agnostic geometry generation.

    Attributes:
        use_mc_chain_growth: Use MC self-avoiding random walk per chain
            (False = deterministic linear placement).
        mc_max_attempts: Max placement attempts per monomer in chain growth.
        mc_bond_angle_min: Minimum deflection angle (deg) for chain growth
            of variants without open-valence data (legacy geometry); not a
            bond angle.  Junctions with open-valence data take their bond
            angles from the embedded monomers and ignore it.
        mc_bond_angle_max: Maximum deflection angle (deg), see above.
        mc_intrachain_exclude_neighbors: Neighbors excluded from the
            intra-chain monomer-sphere test (only for repeat units without
            open-valence data; the others are tested atom by atom).
        offset: Nominal monomer-monomer spacing (Angstrom).
        offset_spacing: Extra spacing added to measured monomer length in
            the legacy straight-line deterministic placement (variants
            without open-valence data only).
        rotate: Rotation angle (deg) applied to every second monomer in the
            legacy straight-line deterministic placement (variants without
            open-valence data only).
        rng_seed: Optional seed for reproducible MC chain growth. None
            keeps the legacy global NumPy RNG path.
        conformer_seed: Optional RDKit ETKDG randomSeed for conformer
            embedding. None keeps the historical default of 42.
        sample_backbone_torsions: MC chain growth also samples the
            rotatable backbone torsions inside the repeat units
            (trans/gauche, from a library of up to 64 conformers per
            repeat unit, each written as its own variant; see
            pipeline/backbone_conformers.py).  False keeps every repeat
            unit rigid in its embedded conformation (backbone torsions
            anti), the earlier behaviour.
    """
    use_mc_chain_growth: bool = True
    mc_max_attempts: int = 10000
    mc_bond_angle_min: float = 50.0
    mc_bond_angle_max: float = 90.0
    mc_intrachain_exclude_neighbors: int = 2
    offset: float = 4.0
    offset_spacing: float = 2.0
    rotate: float = 90.0
    rng_seed: Optional[int] = None
    conformer_seed: Optional[int] = None
    sample_backbone_torsions: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GeometryResult:
    """Handle to a written geometry artifact."""
    directory: Path
    data: Dict[str, Any]

    @property
    def dir(self) -> str:
        """Geometry directory path (string form for convenience)."""
        return str(self.directory)

    @property
    def json_path(self) -> Path:
        return self.directory / GEOMETRY_FILENAME


def is_molecule_model(model: object) -> bool:
    """Detect Molecule models (vs Polymer) by their type flag."""
    return bool(getattr(model, "_is_molecule", False))


def is_inorganic_component(model: object) -> bool:
    """
    Detect inorganic stage-1 components (nanoparticles, built-in slab
    adapters): objects flagged ``_is_inorganic_component`` that provide
    ``geometry_entry(component_id) -> dict``.
    """
    return getattr(model, "_is_inorganic_component", False) is True


class GeometryBuilder:
    """
    Stage 1: build force-field-agnostic geometry for a set of models.

    Example:
        >>> geom = GeometryBuilder(system, name="peo", config=GeometryConfig())
        >>> result = geom.build([polymer])
        >>> result.dir
        '<out>/peo/geometry'
    """

    def __init__(
        self,
        system: object,
        name: str,
        config: Optional[GeometryConfig] = None,
    ) -> None:
        """
        Args:
            system: System object providing get_folder_path().
            name: Project name; geometry goes to <out>/<name>/geometry/.
            config: GeometryConfig (defaults to MC chain growth).
        """
        self.system = system
        self.name = name
        self.config = config or GeometryConfig()
        self.project_dir = Path(system.get_folder_path()) / name
        self.geometry_dir = self.project_dir / GEOMETRY_DIRNAME

        # RDKit helpers (typing-free: no force field involved at this stage)
        self._conformer_gen = ConformerGenerator(
            random_seed=self._effective_conformer_seed(), verbose=False
        )
        self._chain_builder = ChainBuilder(verbose=False)
        # Fragments are embedded with their cut bonds capped (proper
        # geometry at the connection atoms + recorded open valences);
        # MC growth needs backbones that random junction torsions can coil
        self._chain_splitter = ChainSplitter(
            _CappedConformerGenerator(
                random_seed=self._effective_conformer_seed(), verbose=False,
                coil=bool(getattr(self.config, "use_mc_chain_growth", False)),
            ),
            verbose=False,
        )
        self._aligner = BackboneAligner(verbose=False)
        # Local NumPy stream for MC chain growth; rebuilt at every build().
        self._rng = None

    def _effective_conformer_seed(self) -> int:
        """RDKit seed actually used; unset keeps the historical 42."""
        seed = getattr(self.config, "conformer_seed", None)
        return 42 if seed is None else int(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build(self, models: List[object],
              substrate_models: Optional[List[object]] = None,
              inorganic: Optional[List[object]] = None) -> GeometryResult:
        """
        Build geometry for all models and write geometry.json.

        Args:
            models: List of Polymer and/or Molecule model objects (film),
                optionally mixed with inorganic components (e.g.
                Nanoparticle), which are routed to the inorganic section.
            substrate_models: Optional list of models forming a physical
                substrate slab. Processed identically to film models, but
                their chains/molecules are tagged role="substrate" so the
                packing stage can place them into the slab region.
            inorganic: Optional extra inorganic components (e.g. the
                built-in slab adapter generate() creates for
                SubstrateSpec(builder=...)).

        Returns:
            GeometryResult with the geometry directory and data dict.

        Raises:
            GenerationError: On SMILES/embedding/splitting failures.
        """
        # Rebuild the local stream on every build() so repeated runs on the
        # same builder are reproducible. Without a seed, keep the legacy
        # global NumPy RNG path used by direct callers.
        self._rng = (
            np.random.default_rng(self.config.rng_seed)
            if self.config.rng_seed is not None else None
        )

        components = [m for m in models if is_inorganic_component(m)]
        components += list(inorganic or [])
        models = [m for m in models if not is_inorganic_component(m)]

        chain_graphs: Dict[str, Any] = {}
        variants: Dict[str, Any] = {}
        chains: List[Dict[str, Any]] = []
        molecules: List[Dict[str, Any]] = []

        partitioned = (
            [(m, "film", None) for m in models]
            + [(m, "substrate", None) for m in (substrate_models or [])]
        )
        # grafted chains of inorganic components: regular chains tagged
        # role "graft" + owner; the owner anchors them in its entry
        for comp in components:
            for gm in getattr(comp, "graft_models", lambda: [])():
                partitioned.append((gm, "graft", comp.component_id))

        poly_model_idx = 0
        for model, role, owner in partitioned:
            if is_molecule_model(model):
                molecules.append(self._build_molecule_entry(model, role))
            else:
                model_id = f"model_{poly_model_idx}"
                base_name = f"monomer_{poly_model_idx}"
                poly_model_idx += 1
                n_before = len(chains)
                self._build_polymer_entries(
                    model, model_id, base_name,
                    chain_graphs, variants, chains,
                    role=role,
                )
                if owner is not None:
                    for k, chain in enumerate(chains[n_before:]):
                        chain["graft_of"] = owner
                        chain["graft_index"] = k

        # Inorganic components last: their builders use private RNGs, so
        # the organic geometry is identical with or without them.
        inorganic_entries = self._build_inorganic_entries(
            components, {"chains": chains, "variants": variants})

        mc_config = self.config.to_dict()
        # Record the seed that actually embedded the conformers (42 when
        # unset), not the unset marker.
        mc_config["conformer_seed"] = self._effective_conformer_seed()

        data = {
            "format_version": (GEOMETRY_FORMAT_VERSION if inorganic_entries
                               else GEOMETRY_FORMAT_VERSION_ORGANIC),
            "created_with": {"autopoly_version": self._autopoly_version()},
            "mc_config": mc_config,
            "chain_graphs": chain_graphs,
            "variants": variants,
            "chains": chains,
            "molecules": molecules,
        }
        if inorganic_entries:
            data["inorganic"] = inorganic_entries

        self.geometry_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.geometry_dir / GEOMETRY_FILENAME
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(
            f"Geometry written to {json_path}: "
            f"{len(chains)} chains, {len(variants)} variants, "
            f"{len(molecules)} molecule species"
            + (f", {len(inorganic_entries)} inorganic components"
               if inorganic_entries else "")
        )
        return GeometryResult(directory=self.geometry_dir, data=data)

    @staticmethod
    def _build_inorganic_entries(components: List[object],
                                 geometry: Optional[Dict[str, Any]] = None
                                 ) -> List[Dict[str, Any]]:
        """geometry.json inorganic entries with unique component IDs."""
        from ..core.exceptions import ValidationError

        entries: List[Dict[str, Any]] = []
        used = set()
        for k, comp in enumerate(components):
            default_id = getattr(comp, "component_id", None) or f"inorganic_{k + 1}"
            if getattr(comp, "grafts", None) is not None:
                entry = comp.geometry_entry(default_id, geometry=geometry)
            else:
                entry = comp.geometry_entry(default_id)
            if entry["id"] in used:
                raise ValidationError(
                    f"Duplicate inorganic component id '{entry['id']}'; give "
                    "each nanoparticle species a unique name"
                )
            used.add(entry["id"])
            entries.append(entry)
        return entries

    @staticmethod
    def load(geometry_dir: str) -> Dict[str, Any]:
        """Load a geometry.json artifact and check its format version."""
        from ..core.exceptions import ValidationError

        path = Path(geometry_dir) / GEOMETRY_FILENAME
        if not path.is_file():
            raise ValidationError(f"geometry.json not found: {path}")
        with open(path) as f:
            data = json.load(f)
        version = int(data.get("format_version", 0))
        data.setdefault("inorganic", [])
        if version > GEOMETRY_FORMAT_VERSION:
            raise ValidationError(
                f"Unsupported geometry.json format_version {version} "
                f"(supported up to {GEOMETRY_FORMAT_VERSION})"
            )
        return data

    # ------------------------------------------------------------------
    # Polymer processing
    # ------------------------------------------------------------------
    def _build_polymer_entries(
        self,
        model: object,
        model_id: str,
        base_name: str,
        chain_graphs: Dict[str, Any],
        variants: Dict[str, Any],
        chains: List[Dict[str, Any]],
        role: str = "film",
    ) -> None:
        """Build chain graph, variants, and per-chain placements for a Polymer."""
        topology = getattr(model, "topology", "linear")
        dop = model.dop

        # 1. Assemble the chain graph from complement SMILES
        try:
            chain_mol, inter_bond_markers = self._chain_builder.build_chain(
                model.sequence
            )
        except Exception as e:
            raise GenerationError(
                f"Chain building failed for {model_id} "
                f"(sequence={model.sequence}): {e}"
            ) from e

        # 2. Give every atom a unique chain-level map number. Inter-bond
        #    marker atoms keep their existing (already unique) numbers.
        next_map = GEOM_MAP_BASE
        for atom in chain_mol.GetAtoms():
            if atom.GetAtomMapNum() == 0:
                atom.SetAtomMapNum(next_map)
                next_map += 1

        chain_graphs[model_id] = {
            "smiles_mapped": Chem.MolToSmiles(chain_mol),
            "atom_count": chain_mol.GetNumAtoms(),
        }

        # 3. Embed conformers + split into per-position variants (no typing)
        try:
            if inter_bond_markers:
                position_variants = self._chain_splitter.split_chain(
                    chain_mol, inter_bond_markers, base_name, force_field="none"
                )
                position_variants = [
                    self._align_variant(v) for v in position_variants
                ]
            else:
                # DOP=1: the whole chain is a single standalone monomer
                position_variants = [self._single_variant(chain_mol, base_name)]
        except Exception as e:
            raise GenerationError(
                f"Chain splitting/embedding failed for {model_id}: {e}"
            ) from e

        # 4. Deduplicate variants by (variant type, mapless SMILES) so
        #    chemically identical positions share one .lt file.
        unique, by_position = self._deduplicate_variants(
            position_variants, topology, base_name
        )

        # 5. Serialize unique variants (plus mirrored _T1 variants), and
        #    the backbone conformers of middle variants for MC growth
        sample_torsions = (topology != "ring"
                           and self.config.use_mc_chain_growth
                           and getattr(self.config, "sample_backbone_torsions",
                                       False))
        base_records = {}
        for variant in unique.values():
            name = self._variant_filename(variant, base_name)
            base_records[name] = self._serialize_variant(variant, name,
                                                         model_id)
        # torsion distribution of every junction (linear chains)
        junction_models = None
        if topology != "ring" and len(position_variants) > 1:
            junction_models = self._junction_models(
                position_variants, by_position, base_records, chain_mol)
        # middle variants whose junction torsion distributions do not let a
        # pilot chain grow (their junctions are then free)
        crowded = set()
        for variant in unique.values():
            name = self._variant_filename(variant, base_name)
            variants[name] = base_records[name]
            t1_name = f"{name}_T1"
            variants[t1_name] = self._serialize_variant(
                variant, t1_name, model_id, t1_of=name
            )
            if (variant.variant_type == "middle" and topology != "ring"
                    and self.config.use_mc_chain_growth):
                junction = self._self_junction(name, by_position,
                                               junction_models)
                kept = self._settle_middle_unit(name, variants, chain_mol,
                                                junction, sample_torsions)
                if junction is not None and kept.is_free \
                        and not junction.is_free:
                    crowded.add(name)
        if crowded:
            junction_models = [
                FREE if (by_position[k][0] in crowded
                         or by_position[k + 1][0] in crowded) else m
                for k, m in enumerate(junction_models)]

        # 6. Per-chain placements
        for chain_idx, chain_smiles in enumerate(model.sequenceSet):
            position_names = []
            for pos_idx, smiles in enumerate(chain_smiles):
                has_t1 = "_T1" in smiles
                name, name_t1 = by_position[pos_idx]
                position_names.append(name_t1 if has_t1 else name)

            placements = self._compute_chain_placements(
                position_names, variants, topology, chain_idx,
                junction_models,
            )
            chain = {
                "id": f"chain_{len(chains)}",
                "model_id": model_id,
                "topology": topology,
                "placements": placements,
                "n_monomers": len(position_names),
                "radius": self._chain_radius(topology, dop),
                "role": role,
            }
            if junction_models is not None:
                chain["junction_torsions"] = [m.to_dict()
                                              for m in junction_models]
            chains.append(chain)

    def _junction_models(self, position_variants: list,
                         by_position: List[Tuple[str, str]],
                         records: Dict[str, Dict[str, Any]],
                         chain_mol: Chem.Mol) -> List[JunctionTorsion]:
        """
        Torsion distribution of each junction of a linear chain (junction k
        joins positions k and k+1), classified on the whole-chain molecule
        (classify_junction).  The reference atoms are the backbone
        neighbours of the connection atoms in the position's variant
        (``records``: base variants by name), the atoms chain growth and
        regrowth measure the torsion with.
        """
        chain_atom = {a.GetAtomMapNum(): a for a in chain_mol.GetAtoms()}

        def map_num(mol: Chem.Mol, idx: int) -> int:
            atom = mol.GetAtomWithIdx(idx)
            return (atom.GetIntProp(GEOM_MAP_PROP)
                    if atom.HasProp(GEOM_MAP_PROP) else atom.GetAtomMapNum())

        templates: Dict[str, MonomerTemplate] = {}

        def template(name: str) -> MonomerTemplate:
            if name not in templates:
                templates[name] = self._template_from_variant(name,
                                                              records[name])
            return templates[name]

        def atom_of(name: str, idx: Optional[int]) -> Optional[Chem.Atom]:
            if idx is None:
                return None
            return chain_atom.get(records[name]["atoms"][idx]["map_num"])

        models: List[JunctionTorsion] = []
        cache: Dict[Tuple[str, str], JunctionTorsion] = {}
        for k in range(len(position_variants) - 1):
            prev_name, cur_name = by_position[k][0], by_position[k + 1][0]
            if (prev_name, cur_name) in cache:
                models.append(cache[(prev_name, cur_name)])
                continue
            prev, cur = template(prev_name), template(cur_name)
            model = FREE
            if junction_ready(prev, cur):
                a_idx = prev.backbone_neighbor("right")
                d_idx = cur.backbone_neighbor("left")
                b = atom_of(prev_name, prev.right_index)
                c = atom_of(cur_name, cur.left_index)
                # the junction bond itself, between the real positions
                left_var, right_var = position_variants[k], position_variants[k + 1]
                bond_b = chain_atom.get(map_num(
                    left_var.mol, left_var.connection_atoms[1]))
                bond_c = chain_atom.get(map_num(
                    right_var.mol, right_var.connection_atoms[0]))
                bond = (None if bond_b is None or bond_c is None else
                        chain_mol.GetBondBetweenAtoms(bond_b.GetIdx(),
                                                      bond_c.GetIdx()))
                if b is not None and c is not None:
                    model = classify_junction(
                        bond, atom_of(prev_name, a_idx), b, c,
                        atom_of(cur_name, d_idx),
                        atoms=(None if a_idx is None or d_idx is None
                               else (int(a_idx), int(d_idx))))
            cache[(prev_name, cur_name)] = model
            models.append(model)
        kinds = {}
        for m in models:
            kinds[m.kind] = kinds.get(m.kind, 0) + 1
        logger.debug(f"Junction torsions: {kinds}")
        return models

    @staticmethod
    def _self_junction(name: str, by_position: List[Tuple[str, str]],
                       models: Optional[List[JunctionTorsion]]
                       ) -> Optional[JunctionTorsion]:
        """Model of a junction joining variant ``name`` to itself, if any."""
        if models is None:
            return None
        for k, model in enumerate(models):
            if by_position[k][0] == name and by_position[k + 1][0] == name:
                return model
        return None

    def _align_variant(self, variant):
        """BackboneAligner alignment, carrying the open valences along."""
        aligned = self._aligner.align_for_lt_file(variant)
        _carry_open_valences(variant.mol, aligned.mol)
        return aligned

    def _single_variant(self, chain_mol: Chem.Mol, base_name: str):
        """
        Build a 'single' MonomerVariant for a DOP=1 chain.

        The chain molecule (already built from SMILES with explicit Hs and
        per-atom map numbers) gets a conformer; atom map numbers are stashed
        in the geom_map property for the stage-2 type join.
        """
        from ..monomers.monomer_generator import MonomerVariant

        mol = self._conformer_gen.generate_conformer(Chem.Mol(chain_mol))
        for atom in mol.GetAtoms():
            map_num = atom.GetAtomMapNum()
            if map_num > 0:
                atom.SetIntProp(GEOM_MAP_PROP, map_num)
        return MonomerVariant(
            base_name=base_name,
            variant_type="single",
            mol=mol,
            smiles=Chem.MolToSmiles(mol),
            connection_atoms=(0, mol.GetNumAtoms() - 1),
            force_field="none",
            position=0,
        )

    def _deduplicate_variants(
        self,
        position_variants: list,
        topology: str,
        base_name: str,
    ) -> Tuple[Dict[tuple, object], List[Tuple[str, str]]]:
        """
        Deduplicate per-position variants and build the position -> name map.

        Mirrors the legacy monomer_processing behavior: chemically distinct
        monomers of the same variant type each get their own file; ring
        topologies use middle variants for every position.

        Returns:
            (unique_variants, by_position) where by_position maps each chain
            position to (name, name_t1).
        """
        unique: Dict[tuple, object] = {}
        for variant in position_variants:
            key = (variant.variant_type, self._mapless_smiles(variant.mol))
            if key not in unique:
                unique[key] = variant

        if topology == "ring":
            ring_variants = {
                ("ring", key[1]): v for key, v in unique.items() if key[0] == "middle"
            }
            if not ring_variants:
                ring_variants = {
                    ("ring", key[1]): v for key, v in unique.items() if key[0] == "first"
                }
            if ring_variants:
                unique = ring_variants

        # Name each unique variant once (name derives from first position
        # where that chemistry appears, exactly like the legacy naming).
        name_lookup: Dict[tuple, Tuple[str, str]] = {}
        for key, variant in unique.items():
            name = self._variant_filename(variant, base_name)
            name_lookup[key] = (name, f"{name}_T1")

        by_position = []
        for variant in position_variants:
            vt = "ring" if topology == "ring" else variant.variant_type
            key = (vt, self._mapless_smiles(variant.mol))
            if key not in name_lookup:
                # Ring: first/last end chemistry has no middle variant; use
                # the (single) ring variant for every position, matching the
                # legacy "middle variants for all ring positions" policy.
                name_lookup[key] = next(iter(name_lookup.values()))
            by_position.append(name_lookup[key])

        return unique, by_position

    @staticmethod
    def _variant_filename(variant, base_name: str) -> str:
        """Deterministic, FF-independent variant class/file name."""
        suffix_map = {"first": "le", "last": "re", "single": "single"}
        suffix = suffix_map.get(variant.variant_type, "i")
        return f"{base_name}_{variant.position}{suffix}"

    def _serialize_variant(
        self,
        variant,
        name: str,
        model_id: str,
        t1_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Serialize a MonomerVariant into geometry.json form.

        Atoms are stored in LT output order (connection atoms first), each
        carrying its chain-level map number. For _T1 variants the coordinates
        are mirrored in z.
        """
        mol = variant.mol
        conn_left, conn_right = variant.connection_atoms
        order = compute_lt_atom_order(
            mol, variant.variant_type, conn_left, conn_right
        )
        position_of = {atom_idx: pos for pos, atom_idx in enumerate(order)}

        conf = mol.GetConformer(0) if mol.GetNumConformers() > 0 else None
        atoms = []
        for atom_idx in order:
            atom = mol.GetAtomWithIdx(atom_idx)
            if atom.HasProp(GEOM_MAP_PROP):
                map_num = atom.GetIntProp(GEOM_MAP_PROP)
            else:
                map_num = atom.GetAtomMapNum()
            if conf is not None:
                pos = conf.GetAtomPosition(atom_idx)
                coords = [pos.x, pos.y, pos.z]
            else:
                coords = [0.0, 0.0, 0.0]
            if t1_of is not None:
                coords[2] = -coords[2]
            atoms.append({
                "map_num": int(map_num),
                "element": atom.GetSymbol(),
                "coords": coords,
            })

        bonds = [
            [position_of[b.GetBeginAtomIdx()], position_of[b.GetEndAtomIdx()]]
            for b in mol.GetBonds()
        ]

        # Singles/molecules have no polymerization connection points
        has_connections = variant.variant_type not in ("single", "molecule")
        record = {
            "model_id": model_id,
            "variant_type": variant.variant_type,
            "atoms": atoms,
            "bonds": bonds,
            "connection_atoms": {
                "left": position_of.get(conn_left) if has_connections else None,
                "right": position_of.get(conn_right) if has_connections else None,
            },
            "t1_variant_of": t1_of,
        }
        # Unit direction of the bond cut at each real connection atom
        # ("[*]"), same frame as the coordinates (mirrored for _T1)
        open_valence = (_open_valence_record(mol, variant.variant_type,
                                             conn_left, conn_right)
                        if has_connections else None)
        if open_valence is not None:
            if t1_of is not None:
                open_valence = {
                    side: None if v is None else [v[0], v[1], -v[2]]
                    for side, v in open_valence.items()
                }
            record["open_valence"] = open_valence
        return record

    def _settle_middle_unit(self, name: str, variants: Dict[str, Any],
                            chain_mol: Chem.Mol,
                            junction: Optional[JunctionTorsion],
                            sample: bool) -> JunctionTorsion:
        """
        Backbone conformer library (with ``sample``) and junction torsions
        of middle variant ``name`` for MC chain growth.  The library is
        added to ``variants`` when chains grown from it can coil
        (_library_coils).  Rotational-isomeric junction torsions
        (``junction``: the junction joining the variant to itself; generic
        states, set by sterics alone) are kept when pilot chains grow with
        them about as well as with uniform junction torsions
        (_junction_pilot); otherwise (PMMA) the junctions are sampled
        uniformly, and the library is checked again with free junctions.
        Planar (amide, ester, ...) junctions are always kept.  Returns the
        junction distribution kept (FREE when none).
        """
        members = self._backbone_conformers(name, variants, chain_mol) \
            if sample else {}
        keep = bool(members) and self._library_coils(name, variants, members,
                                                     junction)
        if junction is None:
            junction = FREE
        if junction.kind == "ris" and not self._junction_pilot(
                name, variants, members if keep else {}, junction):
            logger.info(
                f"{name}: pilot chains grow less often with {junction.kind} "
                f"junction torsions {list(junction.states)} deg than with "
                "uniform ones; the junctions of this repeat unit are sampled "
                "uniformly")
            junction = FREE
            if members and not keep:
                keep = self._library_coils(name, variants, members, junction)
        if keep:
            variants.update(members)
        return junction

    #: Pilot chains grown per junction torsion distribution, and their
    #: length (see _junction_pilot).
    JUNCTION_PILOT_CHAINS = 4
    JUNCTION_PILOT_MONOMERS = 32

    def _junction_pilot(self, name: str, variants: Dict[str, Any],
                        members: Dict[str, Dict[str, Any]],
                        junction: JunctionTorsion) -> bool:
        """
        Whether chains of middle variant ``name`` grow with junction
        torsions ``junction`` (drawing from the conformer library
        ``members`` if not empty).  JUNCTION_PILOT_CHAINS pilot chains of
        JUNCTION_PILOT_MONOMERS units are grown, one attempt each with the
        small PILOT_BUDGET; if not all of them grow, the same pilots are
        grown with uniform junction torsions, and the distribution is kept
        unless those grow more often.  PMMA's 32-unit pilots grew in 1 of
        6 attempts with rotational-isomeric junctions and in 5 of 6 with
        uniform ones (its bulky alpha substituents shift the real
        states); every other polymer tested grew in all attempts either
        way.
        """
        grown = self._pilot_chains(name, variants, members, junction)
        if grown == self.JUNCTION_PILOT_CHAINS:
            return True
        return grown >= self._pilot_chains(name, variants, members, FREE)

    def _pilot_chains(self, name: str, variants: Dict[str, Any],
                      members: Dict[str, Dict[str, Any]],
                      junction: JunctionTorsion) -> int:
        """
        How many of JUNCTION_PILOT_CHAINS pilot chains of middle variant
        ``name`` (randomly mixed with its mirror image) grow with junction
        torsions ``junction``, one attempt each (seeded per variant: the
        same pilots for every distribution).
        """
        n = self.JUNCTION_PILOT_MONOMERS
        templates = {suffix: self._template_from_variant(
            name + suffix, variants[name + suffix]) for suffix in ("", "_T1")}
        options = None
        if members:
            options = {}
            for suffix in ("", "_T1"):
                own = [c for c, e in members.items()
                       if e["conformer_of"] == name + suffix]
                options[suffix] = (
                    [self._template_from_variant(c, members[c]) for c in own],
                    [members[c]["conformer"]["weight"] for c in own])
        base = templates[""]
        half = n * (2.0 * float(np.max(np.linalg.norm(
            base.get_all_coords() - base.get_center(), axis=1))) + 2.0)
        rng = np.random.default_rng(
            (self._effective_conformer_seed(), zlib.crc32(name.encode()), 2))
        grown = 0
        for _ in range(self.JUNCTION_PILOT_CHAINS):
            mirror = ["_T1" if m else "" for m in rng.random(n) < 0.5]
            trials, lookahead, backtracks = self.PILOT_BUDGET
            growth = ChainGrowthMC(
                CollisionDetector(((-half, half),) * 3, cell_size=5.0),
                trials,
                intrachain_exclude_neighbors=(
                    self.config.mc_intrachain_exclude_neighbors),
                rng=rng,
            )
            growth.lookahead_trials = lookahead
            growth.max_backtracks_per_monomer = backtracks
            try:
                growth.grow_chain_from_templates(
                    [templates[m] for m in mirror],
                    alternatives=(None if options is None
                                  else [options[m] for m in mirror]),
                    junction_torsions=[junction] * (n - 1))
                grown += 1
            except RuntimeError:
                continue
        return grown

    def _backbone_conformers(self, name: str, variants: Dict[str, Any],
                             chain_mol: Chem.Mol) -> Dict[str, Dict[str, Any]]:
        """
        Backbone conformer library of middle variant ``name``: variants
        "<name>_c<k>" (k = 1, 2, ...) and their mirrors "<name>_c<k>_T1",
        with the same atoms, map numbers and bonds as ``name`` (empty when
        it has none).  A conformer record carries "conformer_of" (its base
        variant: ``name``, or "<name>_T1" for a mirror) and "conformer"
        (index, weight, torsion values).
        """
        record = variants[name]
        valence = record.get("open_valence") or {}
        conn = record["connection_atoms"]
        if valence.get("left") is None or valence.get("right") is None:
            return {}
        rotatable = self._rotatable_backbone_bonds(record, chain_mol)
        library = conformer_library(
            [a["element"] for a in record["atoms"]],
            np.array([a["coords"] for a in record["atoms"]], dtype=float),
            record["bonds"], conn["left"], conn["right"],
            valence["left"], valence["right"],
            [(a, b) for a, b, _ in rotatable],
            seed=(self._effective_conformer_seed(),
                  zlib.crc32(name.encode())),
            kinds=[kind for _, _, kind in rotatable],
        )
        members: Dict[str, Dict[str, Any]] = {}
        for k, conformer in enumerate(library, start=1):
            info = {"index": k, "weight": conformer.weight,
                    "torsions": list(conformer.torsions)}
            cname = f"{name}_c{k}"
            entry = dict(
                record,
                atoms=[dict(a, coords=[float(x) for x in xyz])
                       for a, xyz in zip(record["atoms"], conformer.coords)],
                open_valence={
                    "left": [float(x) for x in conformer.left_valence],
                    "right": [float(x) for x in conformer.right_valence],
                },
                conformer_of=name,
                conformer=info,
            )
            members[cname] = entry
            flip = np.array([1.0, 1.0, -1.0])
            members[f"{cname}_T1"] = dict(
                entry,
                atoms=[dict(a, coords=[float(x) for x in
                                       np.asarray(a["coords"]) * flip])
                       for a in entry["atoms"]],
                open_valence={side: [float(x) for x in np.asarray(v) * flip]
                              for side, v in entry["open_valence"].items()},
                t1_variant_of=cname,
                conformer_of=f"{name}_T1",
                conformer=dict(info, torsions=[-t for t in info["torsions"]]),
            )
        return members

    #: Monomers of the pilot chain that checks a library with crankshaft
    #: members (_library_coils) or junction torsions (_junction_pilot).
    PILOT_MONOMERS = 16
    #: Pilot chains tried before a library / junction distribution counts
    #: as unusable.
    PILOT_ATTEMPTS = 3
    #: Growth budgets of a pilot chain (torsion trials per visit,
    #: look-ahead trials, backtracks per monomer): a library whose bending
    #: members do not fit is found without the full budgets of real chains.
    PILOT_BUDGET = (100, 50, 2)

    def _library_coils(self, name: str, variants: Dict[str, Any],
                       members: Dict[str, Dict[str, Any]],
                       junction: Optional[JunctionTorsion] = None) -> bool:
        """
        Whether chains grown from the conformer library of middle variant
        ``name`` can coil.

        A member whose open valences are antiparallel (the all-trans
        conformer of a vinyl-type unit) is a crankshaft: a chain of such
        units is straight whatever its junction torsions, which is why the
        base variant has one torsion at COIL_TORSION instead.  Such a
        library coils only through its other members (gauche), and in
        crowded backbones those never fit next to their neighbours (PMMA:
        every unit of the grown chains was all-trans, and the chains came
        out about three times as long as before).  So a pilot chain of
        PILOT_MONOMERS units (randomly mixed with the mirror image) is
        grown from the library, with the small PILOT_BUDGET: if bending
        members fill less than a quarter of their share of the library at
        its interior positions (the first unit is drawn freely, the last
        has no look-ahead), or no pilot chain grows, the library is
        dropped and the base variant is used.
        """
        own = [c for c, e in members.items() if not e.get("t1_variant_of")]
        cos_limit = _CappedConformerGenerator.ANTIPARALLEL_COS
        bends = {}
        for c, e in members.items():
            left = np.asarray(e["open_valence"]["left"])
            right = np.asarray(e["open_valence"]["right"])
            bends[c] = float(np.dot(left, right)) >= cos_limit
        if all(bends[c] for c in own):
            return True
        weights = [members[c]["conformer"]["weight"] for c in own]
        share = sum(w for c, w in zip(own, weights) if bends[c])

        def choices(suffix: str):
            return ([self._template_from_variant(c + suffix, members[c + suffix])
                     for c in own], weights)

        options = {"": choices(""), "_T1": choices("_T1")}
        base = self._template_from_variant(name, variants[name])
        rng = np.random.default_rng(
            (self._effective_conformer_seed(), zlib.crc32(name.encode()), 1))
        n = self.PILOT_MONOMERS
        half = n * (2.0 * float(np.max(np.linalg.norm(
            base.get_all_coords() - base.get_center(), axis=1))) + 2.0)
        for _ in range(self.PILOT_ATTEMPTS):
            mirror = rng.random(n) < 0.5
            alternatives = [options["_T1" if m else ""] for m in mirror]
            trials, lookahead, backtracks = self.PILOT_BUDGET
            growth = ChainGrowthMC(
                CollisionDetector(((-half, half),) * 3, cell_size=5.0),
                trials,
                intrachain_exclude_neighbors=(
                    self.config.mc_intrachain_exclude_neighbors),
                rng=rng,
            )
            growth.lookahead_trials = lookahead
            growth.max_backtracks_per_monomer = backtracks
            try:
                placed = growth.grow_chain_from_templates(
                    [base] * n, alternatives=alternatives,
                    junction_torsions=(None if junction is None
                                       else [junction] * (n - 1)))
            except RuntimeError:
                continue
            interior = placed[1:-1]
            used = sum(bends[p.template.monomer_name]
                       for p in interior) / len(interior)
            if used >= share / 4:
                return True
            logger.info(
                f"{name}: backbone conformers that bend the chain fill "
                f"{used:.0%} of a pilot chain (library share {share:.0%}); "
                "the repeat unit is kept rigid (base conformation)")
            return False
        logger.info(f"{name}: no pilot chain grew from its backbone "
                    "conformers; the repeat unit is kept rigid")
        return False

    @staticmethod
    def _rotatable_backbone_bonds(record: Dict[str, Any], chain_mol: Chem.Mol
                                  ) -> List[Tuple[int, int, str]]:
        """
        Rotatable bonds on the path between a middle variant's connection
        atoms, as (a, b, kind) with variant atom indices, ``a`` nearer the
        left connection atom, and kind "ris" (two sp3 atoms) or "free"
        (any other single acyclic bond that is not planar: aryl-X,
        sp2-sp3); see bond_kind.  Bond types and hybridizations are those
        of the whole chain.
        """
        conn = record["connection_atoms"]
        atoms = record["atoms"]
        path = backbone_path(len(atoms), record["bonds"],
                             conn["left"], conn["right"])
        chain_atom = {a.GetAtomMapNum(): a for a in chain_mol.GetAtoms()}
        rotatable = []
        for a, b in zip(path, path[1:]):
            atom_a = chain_atom.get(atoms[a]["map_num"])
            atom_b = chain_atom.get(atoms[b]["map_num"])
            if atom_a is None or atom_b is None:
                continue
            bond = chain_mol.GetBondBetweenAtoms(atom_a.GetIdx(),
                                                 atom_b.GetIdx())
            kind = bond_kind(bond, atom_a, atom_b)
            if kind in ("ris", "free"):
                rotatable.append((a, b, kind))
        return rotatable

    # ------------------------------------------------------------------
    # Chain placements
    # ------------------------------------------------------------------
    def _compute_chain_placements(
        self,
        position_names: List[str],
        variants: Dict[str, Any],
        topology: str,
        chain_idx: int,
        junction_torsions: Optional[List[JunctionTorsion]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Compute per-monomer transforms for one chain (``junction_torsions``:
        torsion distribution per junction, None = all free).
        """
        n = len(position_names)
        if n == 1:
            # Single monomers are placed as whole units at box-packing time
            return [self._placement(position_names[0], None, None)]
        if topology == "ring":
            return self._ring_placements(position_names, variants)
        if self.config.use_mc_chain_growth:
            return self._mc_placements(position_names, variants, chain_idx,
                                       junction_torsions)
        return self._deterministic_placements(position_names, variants,
                                              junction_torsions)

    def _ring_placements(
        self,
        position_names: List[str],
        variants: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Ring topologies: the monomers are closed into a ring with junction
        bonds near their covalent length and the open valences pointed
        along them as far as the ring allows, without overlaps
        (mc.chain_growth.ring_transforms).
        Variants without open-valence data (geometry written before they
        were recorded) keep the legacy circle of radius
        offset * n / (2 pi), whose junction bonds are about 2.5 A.
        """
        templates = [
            self._template_from_variant(name, variants[name])
            for name in position_names
        ]
        transforms = ring_transforms(templates)
        if transforms is not None:
            return [
                self._placement(name, *self._transform_fields(R, t))
                for name, (R, t) in zip(position_names, transforms)
            ]
        n = len(position_names)
        radius = self.config.offset * n / (2 * np.pi)
        placements = []
        for i, name in enumerate(position_names):
            angle = 2 * np.pi * i / n
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            rotation_angle = float(np.degrees(angle)) + 90.0
            placements.append(self._placement(
                name,
                {"angle_deg": rotation_angle, "axis": [0.0, 0.0, 1.0]},
                [x, y, 0.0],
            ))
        return placements

    def _deterministic_placements(
        self,
        position_names: List[str],
        variants: Dict[str, Any],
        junction_torsions: Optional[List[JunctionTorsion]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Deterministic placement (also the MC fallback).

        Variants with open-valence data are joined across chemically
        oriented junction bonds with trans-first backbone torsions (planar
        junctions: their state first; see
        mc.chain_growth.grow_chain_deterministic).  Variants without it
        (geometry written before open valences were recorded) keep the
        legacy straight-line spacing, whose junctions are collinear.
        """
        templates = [
            self._template_from_variant(name, variants[name])
            for name in position_names
        ]
        if all(junction_ready(a, b) for a, b in zip(templates, templates[1:])):
            transforms = grow_chain_deterministic(
                templates, junction_torsions=junction_torsions)
            return [
                self._placement(name, *self._transform_fields(R, t, i == 0))
                for i, (name, (R, t)) in enumerate(zip(position_names,
                                                       transforms))
            ]
        return self._legacy_linear_placements(position_names, variants)

    @staticmethod
    def _transform_fields(R: np.ndarray, t: np.ndarray, first: bool = False):
        """(rotation dict or None, translation list or None) of a transform."""
        angle, ax, ay, az = rotation_matrix_to_axis_angle(R)
        rotation = None if abs(angle) < 1e-9 else {
            "angle_deg": float(angle), "axis": [float(ax), float(ay), float(az)],
        }
        if first and rotation is None and not np.any(t):
            return None, None
        return rotation, [float(x) for x in t]

    def _legacy_linear_placements(
        self,
        position_names: List[str],
        variants: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Straight-line placement along x (pre-open-valence geometry)."""
        placements = []
        offset_cum = 0.0
        current_offset = self.config.offset
        for i, name in enumerate(position_names):
            if i == 0:
                placements.append(self._placement(name, None, None))
            else:
                placements.append(self._placement(
                    name,
                    {"angle_deg": self.config.rotate * (i % 2), "axis": [1.0, 0.0, 0.0]},
                    [offset_cum, 0.0, 0.0],
                ))
            # Legacy evaluate_offset: spacing after this monomer is the
            # distance between its first two (connection) atoms + margin.
            atoms = variants[name]["atoms"]
            if len(atoms) >= 2:
                c0 = np.array(atoms[0]["coords"])
                c1 = np.array(atoms[1]["coords"])
                current_offset = float(np.linalg.norm(c0 - c1)) + self.config.offset_spacing
            offset_cum += current_offset
        return placements

    def _mc_placements(
        self,
        position_names: List[str],
        variants: Dict[str, Any],
        chain_idx: int,
        junction_torsions: Optional[List[JunctionTorsion]] = None,
    ) -> List[Dict[str, Any]]:
        """
        MC self-avoiding chain growth with retries and deterministic fallback
        (same policy and warnings as the legacy workflow).  Repeat units
        with backbone conformers are grown drawing from them; if all those
        attempts fail, the chain is grown from rigid repeat units first.
        """
        n = len(position_names)
        estimated_chain_length = n**0.6 * 4.0
        box_size = max(
            estimated_chain_length * 3.0,
            calculate_box_size(n, monomer_density=0.05),
        )
        templates = [
            self._template_from_variant(name, variants[name])
            for name in position_names
        ]
        alternatives = self._conformer_alternatives(position_names, variants)
        # The growth box only keeps the walk finite (stage 3 packs the
        # finished chain by its own radius).  Real junction geometry makes
        # chains larger than the n**0.6 estimate, so never let the box be
        # smaller than the chain's maximum reach from the start position
        # (sum of monomer diameters plus a junction bond each).
        reach = sum(
            2.0 * float(np.max(np.linalg.norm(
                t.get_all_coords() - t.get_center(), axis=1))) + 2.0
            for t in templates
        )
        half_box = max(box_size / 2, reach)
        box_bounds = ((-half_box, half_box),) * 3

        # with backbone conformers first; if those chains all fail, rigid
        # repeat units (as without torsion sampling)
        rounds = [alternatives, None] if alternatives is not None else [None]
        for k, choices in enumerate(rounds):
            placements = self._grow_mc(templates, choices, box_bounds,
                                       chain_idx, junction_torsions)
            if placements is not None:
                return placements
            if k + 1 < len(rounds):
                logger.warning(
                    f"MC chain growth failed for chain {chain_idx} with "
                    "sampled backbone torsions; growing it from rigid "
                    "repeat units instead"
                )

        logger.warning(
            "=" * 70 + "\n"
            "WARNING: MC chain growth failed for chain %d after %d attempts.\n"
            "Falling back to DETERMINISTIC placement. The resulting chain\n"
            "coordinates are a crude linear/grid arrangement that may contain\n"
            "atomic clashes — inspect the output system.data before running MD,\n"
            "or increase the box size / mc_max_attempts and regenerate.\n"
            + "=" * 70,
            chain_idx, MAX_CHAIN_RETRIES,
        )
        return self._deterministic_placements(position_names, variants,
                                              junction_torsions)

    def _grow_mc(self, templates: List[MonomerTemplate], alternatives,
                 box_bounds, chain_idx: int,
                 junction_torsions: Optional[List[JunctionTorsion]] = None
                 ) -> Optional[List[Dict[str, Any]]]:
        """Placements of MAX_CHAIN_RETRIES MC growth attempts, or None."""
        cfg = self.config
        for retry in range(MAX_CHAIN_RETRIES):
            collision_detector = CollisionDetector(box_bounds, cell_size=5.0)
            chain_mc = ChainGrowthMC(
                collision_detector,
                cfg.mc_max_attempts,
                bond_angle_min=cfg.mc_bond_angle_min,
                bond_angle_max=cfg.mc_bond_angle_max,
                intrachain_exclude_neighbors=cfg.mc_intrachain_exclude_neighbors,
                rng=self._rng,
            )
            try:
                mc_placements = chain_mc.grow_chain_from_templates(
                    templates, chain_id=chain_idx, alternatives=alternatives,
                    junction_torsions=junction_torsions,
                )
                return [
                    self._placement(
                        p.template.monomer_name,
                        None if np.allclose(p.rotation_matrix, np.eye(3)) else {
                            "angle_deg": p.rotation_axis_angle[0],
                            "axis": list(p.rotation_axis_angle[1:]),
                        },
                        list(p.position),
                    )
                    for p in mc_placements
                ]
            except RuntimeError as e:
                logger.warning(
                    f"MC chain growth attempt {retry + 1}/{MAX_CHAIN_RETRIES} "
                    f"failed for chain {chain_idx}: {e}"
                )
        return None

    def _conformer_alternatives(self, position_names: List[str],
                                variants: Dict[str, Any]):
        """
        Per position, the backbone conformers chain growth draws from
        (templates, weights), or None where the variant has none; None
        when no position has any.
        """
        library: Dict[str, List[Tuple[str, float]]] = {}
        for cname, entry in variants.items():
            if entry.get("conformer_of"):
                library.setdefault(entry["conformer_of"], []).append(
                    (cname, float(entry["conformer"]["weight"])))
        if not any(name in library for name in position_names):
            return None
        templates: Dict[str, MonomerTemplate] = {}
        alternatives = []
        for name in position_names:
            members = library.get(name)
            if not members:
                alternatives.append(None)
                continue
            for cname, _ in members:
                if cname not in templates:
                    templates[cname] = self._template_from_variant(
                        cname, variants[cname])
            alternatives.append(([templates[c] for c, _ in members],
                                 [w for _, w in members]))
        return alternatives

    @staticmethod
    def _template_from_variant(name: str, record: Dict[str, Any]) -> MonomerTemplate:
        """Build an in-memory MonomerTemplate from a geometry variant entry."""
        atoms = [
            AtomData(
                atom_id=f"{a['element']}{i + 1}",
                element=a["element"],
                coords=np.array(a["coords"], dtype=float),
                atom_type="",
                charge=0.0,
            )
            for i, a in enumerate(record["atoms"])
        ]
        conn = record["connection_atoms"]
        left_idx, right_idx = conn["left"], conn["right"]
        valence = record.get("open_valence") or {}
        return MonomerTemplate(
            lt_file=name,
            monomer_name=name,
            monomer_type=record["variant_type"],
            atoms=atoms,
            left_conn_coords=atoms[left_idx].coords if left_idx is not None else None,
            right_conn_coords=atoms[right_idx].coords if right_idx is not None else None,
            left_conn_id=atoms[left_idx].atom_id if left_idx is not None else None,
            right_conn_id=atoms[right_idx].atom_id if right_idx is not None else None,
            bonds=[tuple(b) for b in record.get("bonds", [])],
            left_index=left_idx,
            right_index=right_idx,
            left_valence=(None if valence.get("left") is None
                          else np.array(valence["left"], dtype=float)),
            right_valence=(None if valence.get("right") is None
                           else np.array(valence["right"], dtype=float)),
        )

    @staticmethod
    def _placement(
        variant: str,
        rotation: Optional[Dict[str, Any]],
        translation: Optional[List[float]],
    ) -> Dict[str, Any]:
        return {
            "variant": variant,
            "rotation": rotation,
            "translation": translation,
        }

    def _chain_radius(self, topology: str, dop: int) -> float:
        """SAW collision radius (same formulas as the legacy workflow)."""
        if topology == "ring":
            return self.config.offset * np.sqrt(dop / 12) * 2.0 + 2.0
        return self.config.offset * np.sqrt(dop / 6) * 2.0 + 2.0

    # ------------------------------------------------------------------
    # Molecule processing
    # ------------------------------------------------------------------
    def _build_molecule_entry(self, model: object,
                              role: str = "film") -> Dict[str, Any]:
        """Embed a small molecule conformer and serialize it (no typing)."""
        smiles = model.Smiles
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise GenerationError(f"Invalid molecule SMILES: {smiles}")
        mol = Chem.AddHs(mol)

        # Map numbers = join key for stage-2 typing lookups
        for i, atom in enumerate(mol.GetAtoms()):
            atom.SetAtomMapNum(i + 1)
        smiles_mapped = Chem.MolToSmiles(mol)

        try:
            mol = self._conformer_gen.generate_conformer(mol)
        except Exception as e:
            raise GenerationError(
                f"Conformer generation failed for molecule '{model.molecule_name}' "
                f"({smiles}): {e}"
            ) from e

        # LT output order: heavy atoms first, then hydrogens
        order = [
            i for i in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(i).GetAtomicNum() != 1
        ] + [
            i for i in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(i).GetAtomicNum() == 1
        ]
        position_of = {atom_idx: pos for pos, atom_idx in enumerate(order)}

        conf = mol.GetConformer(0)
        atoms = []
        for atom_idx in order:
            atom = mol.GetAtomWithIdx(atom_idx)
            pos = conf.GetAtomPosition(atom_idx)
            atoms.append({
                "map_num": atom.GetAtomMapNum(),
                "element": atom.GetSymbol(),
                "coords": [pos.x, pos.y, pos.z],
            })

        bonds = [
            [position_of[b.GetBeginAtomIdx()], position_of[b.GetEndAtomIdx()]]
            for b in mol.GetBonds()
        ]

        return {
            "name": model.molecule_name,
            "smiles": smiles,
            "smiles_mapped": smiles_mapped,
            "count": model.Count,
            "atoms": atoms,
            "bonds": bonds,
            "role": role,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _mapless_smiles(mol: Chem.Mol) -> str:
        """Canonical SMILES without atom map numbers (for variant dedup)."""
        m = Chem.Mol(mol)
        for atom in m.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(m)

    @staticmethod
    def _autopoly_version() -> str:
        try:
            from AutoPoly import __version__
            return __version__
        except Exception:
            return "unknown"
