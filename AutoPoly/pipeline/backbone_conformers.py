#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backbone conformer libraries of repeat units (stage 1).

Chain growth places every monomer as a rigid body and samples only the
junction torsions between monomers, so the torsions inside a repeat unit
kept their embedded (anti) values.  A long repeat unit -- the five CH2 of
nylon-6, the diol and diisocyanate parts of a polyurethane -- was then a
straight rod about 10 A long, and the chain could only bend at the
junctions: such chains spanned up to twice the box at melt density.

Here every middle variant gets a small library of conformers that differ in
their rotatable backbone torsions.  Chain growth draws one conformer per
position together with the junction torsion, so the torsions inside the
repeat units are sampled as well.

Rotatable backbone bonds are the single, acyclic bonds on the shortest
path between the two connection atoms, classified on the whole chain as
for the junctions between repeat units (pipeline.geometry.bond_kind):

- between two sp3 atoms ("ris"): a rotational isomeric state, trans
  (180 deg) with probability 1/2, gauche+ or gauche- (+60 / -60 deg) with
  1/4 each (a gauche energy of about 0.5 kcal/mol near room temperature,
  as for polyethylene; no chemistry-specific RIS parameters);
- any other non-planar bond ("free": aryl-O, aryl-C, sp2-sp3 such as
  CH2-C(=O) or O-CH2 of an ester): one of FREE_STATES evenly spaced
  values from the embedded one, each with probability 1/8.  Without them
  repeat units with no sp3-sp3 backbone bond (bisphenol-A polycarbonate,
  polylactide) were rigid, and with planar junctions their chains became
  rigid helices that ran into themselves.

Amide, ester, urethane and conjugated bonds and ring bonds keep their
embedded values.

A library holds the distinct rows of a sample of LIBRARY_ROWS = 64
overlap-free rows.  Rows come in stratified samples of 64: each torsion
column is a random permutation of 32 trans, 16 gauche+ and 16 gauche- (or
of the 8 free values, 8 times each), so every torsion has these
frequencies and the columns are independent of each other.  Rows whose
atoms overlap are dropped: pairs three or more bonds apart closer than the
chain growth contact limit, with the backbone atoms of the two neighbouring
monomers stood in for by carbon caps along the open valences.  The
overlap-free rows of successive samples (at most SAMPLES) are collected
until there are LIBRARY_ROWS of them; a conformer's weight is its share of
them.  So the library is an unbiased sample of the overlap-free
conformations.  (A library used to be the 8-row sample, of 20, with the
most overlap-free rows: compact rows overlap more often, so it favoured
extended conformers, and with 8 shapes of a repeat unit with six
rotatable bonds, nylon-6 chains without excluded volume came out twice
as stiff as the independent torsions they stand for.)

Created on 2026-12-24
@author: zwu
"""
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..mc.chain_growth import (
    DEFAULT_CONTACT_SCALE,
    VDW_RADII,
    dihedral_angle,
    rotation_matrix_from_axis_angle,
)

TRANS, GAUCHE_PLUS, GAUCHE_MINUS = 180.0, 60.0, -60.0
#: Overlap-free rows (sampled conformations) per library.
LIBRARY_ROWS = 64
#: Torsion values (deg) of one stratified column: p(trans) = 1/2,
#: p(gauche+) = p(gauche-) = 1/4.
COLUMN = ((TRANS,) * (LIBRARY_ROWS // 2) + (GAUCHE_PLUS,) * (LIBRARY_ROWS // 4)
          + (GAUCHE_MINUS,) * (LIBRARY_ROWS // 4))
#: Values (deg, from the embedded torsion) of a free bond, equally likely.
FREE_STATES = tuple(45.0 * k for k in range(8))
#: Stratified samples at most drawn to collect LIBRARY_ROWS overlap-free rows.
SAMPLES = 20
#: Length (A) of the cap bonds standing in for the neighbouring monomers.
CAP_BOND = 1.53


@dataclass
class BackboneConformer:
    """One library member, in the atom order and frame of its variant."""
    coords: np.ndarray                  # (n_atoms, 3)
    left_valence: np.ndarray            # unit vector (unchanged)
    right_valence: np.ndarray           # unit vector (rotated with the atoms)
    torsions: Tuple[float, ...]         # set values (deg), path order
    weight: float


def backbone_path(n_atoms: int, bonds: Sequence[Sequence[int]],
                  start: int, end: int) -> List[int]:
    """Shortest bond path from ``start`` to ``end`` (atom indices)."""
    adjacency = _adjacency(n_atoms, bonds)
    previous = {start: None}
    queue = [start]
    for atom in queue:
        if atom == end:
            break
        for other in adjacency[atom]:
            if other not in previous:
                previous[other] = atom
                queue.append(other)
    if end not in previous:
        return []
    path = [end]
    while previous[path[-1]] is not None:
        path.append(previous[path[-1]])
    return path[::-1]


def _adjacency(n_atoms: int, bonds) -> List[List[int]]:
    adjacency: List[List[int]] = [[] for _ in range(n_atoms)]
    for i, j in bonds:
        adjacency[i].append(j)
        adjacency[j].append(i)
    return adjacency


def _side(adjacency: List[List[int]], a: int, b: int) -> Optional[List[int]]:
    """Atoms reached from ``b`` without crossing bond a-b (None in a ring)."""
    seen = {b}
    queue = [b]
    for atom in queue:
        for other in adjacency[atom]:
            if atom == b and other == a:
                continue
            if other == a:
                return None
            if other not in seen:
                seen.add(other)
                queue.append(other)
    return sorted(seen)


class _CappedFragment:
    """
    A variant's atoms plus two caps (atoms n and n+1) along its open
    valences: torsion setting and the overlap test of library rows.
    """

    def __init__(self, elements: Sequence[str], coords: np.ndarray,
                 bonds: Sequence[Sequence[int]], left: int, right: int,
                 left_valence: np.ndarray, right_valence: np.ndarray,
                 rotatable: Sequence[Tuple[int, int]]) -> None:
        n = len(elements)
        self.n = n
        self.left, self.right = left, right
        self.left_valence = left_valence / np.linalg.norm(left_valence)
        right_valence = right_valence / np.linalg.norm(right_valence)
        self.coords = np.vstack([
            coords,
            coords[left] + CAP_BOND * self.left_valence,
            coords[right] + CAP_BOND * right_valence,
        ])
        all_bonds = [tuple(b) for b in bonds] + [(left, n), (right, n + 1)]
        adjacency = _adjacency(n + 2, all_bonds)

        path = backbone_path(n, bonds, left, right)
        position = {atom: k for k, atom in enumerate(path)}
        self.torsions = []   # (prev, a, b, next, moving atoms)
        for a, b in rotatable:
            k = position[a]
            prev = path[k - 1] if k > 0 else n
            nxt = path[k + 2] if k + 2 < len(path) else n + 1
            moving = _side(adjacency, a, b)
            if moving is None or left in moving:
                raise ValueError(f"bond {a}-{b} is not a rotatable backbone bond")
            self.torsions.append((prev, a, b, nxt, np.array(moving)))

        radii = np.array([VDW_RADII.get(e, 1.70) for e in elements]
                         + [VDW_RADII["C"]] * 2)
        topo = self._bond_distances(adjacency)
        i, j = np.nonzero(np.triu(topo >= 3))
        self.pairs = (i, j)
        self.limits = DEFAULT_CONTACT_SCALE * (radii[i] + radii[j])

    @staticmethod
    def _bond_distances(adjacency: List[List[int]]) -> np.ndarray:
        n = len(adjacency)
        topo = np.full((n, n), np.inf)
        for start in range(n):
            topo[start, start] = 0
            queue = [start]
            for atom in queue:
                for other in adjacency[atom]:
                    if topo[start, other] == np.inf:
                        topo[start, other] = topo[start, atom] + 1
                        queue.append(other)
        return topo

    def clearance(self, coords: np.ndarray) -> float:
        """Smallest distance / contact-limit ratio (>= 1.0: no overlap)."""
        i, j = self.pairs
        if len(i) == 0:
            return np.inf
        dist = np.linalg.norm(coords[i] - coords[j], axis=1)
        return float(np.min(dist / self.limits))

    def build(self, values: Sequence[float]) -> np.ndarray:
        """Coordinates (atoms + caps) with the torsions set to ``values`` (deg)."""
        x = self.coords.copy()
        for (prev, a, b, nxt, moving), value in zip(self.torsions, values):
            current = dihedral_angle(x[prev], x[a], x[b], x[nxt])
            R = rotation_matrix_from_axis_angle(x[b] - x[a],
                                                np.radians(value) - current)
            x[moving] = (x[moving] - x[a]) @ R.T + x[a]
        return x


def conformer_library(
    elements: Sequence[str],
    coords: np.ndarray,
    bonds: Sequence[Sequence[int]],
    left: int,
    right: int,
    left_valence: Sequence[float],
    right_valence: Sequence[float],
    rotatable: Sequence[Tuple[int, int]],
    seed: Sequence[int],
    kinds: Optional[Sequence[str]] = None,
) -> List[BackboneConformer]:
    """
    Backbone conformer library of a middle variant (see the module
    docstring); empty when it has no rotatable backbone bond or every
    sampled row overlaps.

    Args:
        elements, coords, bonds: The variant's atoms and bonds.
        left, right: Its connection atoms.
        left_valence, right_valence: Its open valences (unit vectors).
        rotatable: Rotatable backbone bonds (a, b) on the path from
            ``left`` to ``right``, ``a`` the atom nearer to ``left``.
        seed: Seed of the stratified sampling (NumPy SeedSequence entropy).
        kinds: Per rotatable bond, "ris" (default) or "free".

    Returns:
        Conformers by decreasing weight; the atoms on the left of each
        rotated bond keep their positions, so the left valence is unchanged.
    """
    if not rotatable:
        return []
    frag = _CappedFragment(elements, np.asarray(coords, dtype=float), bonds,
                           left, right, np.asarray(left_valence, dtype=float),
                           np.asarray(right_valence, dtype=float), rotatable)
    # rows must not overlap more than the embedded geometry already does
    threshold = min(1.0, frag.clearance(frag.coords)) - 1e-6
    rng = np.random.default_rng(list(seed))
    if kinds is None:
        kinds = ["ris"] * len(rotatable)
    values = []
    for (prev, a, b, nxt, _), kind in zip(frag.torsions, kinds):
        if kind == "free":
            embedded = np.degrees(dihedral_angle(*frag.coords[[prev, a, b,
                                                               nxt]]))
            values.append(tuple(
                float(round((embedded + step + 180.0) % 360.0 - 180.0, 6))
                for step in FREE_STATES) * (LIBRARY_ROWS // len(FREE_STATES)))
        else:
            values.append(COLUMN)

    built: Dict[tuple, Optional[np.ndarray]] = {}

    def accepted(row: tuple) -> bool:
        if row not in built:
            x = frag.build(row)
            built[row] = x if frag.clearance(x) >= threshold else None
        return built[row] is not None

    best: List[tuple] = []
    for _ in range(SAMPLES):
        columns = [rng.permutation(column) for column in values]
        rows = [tuple(float(v) for v in row) for row in zip(*columns)]
        best += [row for row in rows if accepted(row)]
        if len(best) >= LIBRARY_ROWS:
            best = best[:LIBRARY_ROWS]
            break
    if not best:
        return []

    counts = Counter(best)
    order = sorted(dict.fromkeys(best), key=lambda row: -counts[row])
    library = []
    for row in order:
        x = built[row]
        right_valence_new = x[frag.n + 1] - x[right]
        library.append(BackboneConformer(
            coords=x[:frag.n],
            left_valence=frag.left_valence.copy(),
            right_valence=right_valence_new / np.linalg.norm(right_valence_new),
            torsions=row,
            weight=counts[row] / len(best),
        ))
    return library
