#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Distributions of the backbone torsion at a junction between repeat units.

A junction torsion is the dihedral A-B-C-D across the junction bond B-C
(B = right connection atom of one repeat unit, C = left connection atom of
the next, A and D their backbone neighbours; see
``chain_growth.junction_transform``).  Stage 1 classifies every junction of
a chain from the whole-chain molecule:

- ``planar``: a partial double bond, kept trans -- amide, ester, urethane,
  carbonate and thioester junctions (a carbonyl carbon bonded to N, O or
  S), and single bonds between two non-aromatic atoms that each carry a
  double bond (s-trans, e.g. polyacetylene).  One state, a Gaussian spread
  of ``sigma``.
- ``ris``: a single bond between two sp3 atoms: trans (180 deg) with
  probability 1/2, gauche+/- (+-60 deg) with 1/4 each, the states of the
  backbone conformers inside the repeat units, with a Gaussian spread.
- ``free``: any other junction (aryl-O, aryl-aryl, ...): uniform, as all
  junctions were before.

Chain growth (stage 1), deterministic placement and in-box regrowth
(stage 3) draw the torsion of each junction from its distribution.

Created on 2026-12-24
@author: zwu
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

#: Gaussian spread (deg) of a planar (trans) junction.
PLANAR_SIGMA = 8.0
#: Gaussian spread (deg) of a conjugated (s-trans) junction.
CONJUGATED_SIGMA = 10.0
#: Gaussian spread (deg) of a trans/gauche state at an sp3-sp3 junction.
RIS_SIGMA = 10.0
#: Rotational-isomeric states of an sp3-sp3 junction: (deg, probability).
RIS_STATES = ((180.0, 0.5), (60.0, 0.25), (-60.0, 0.25))


@dataclass(frozen=True)
class JunctionTorsion:
    """
    Distribution of one junction torsion (degrees).

    Attributes:
        kind: "free", "planar" or "ris".
        states: Centres of the states.
        weights: Probabilities of the states.
        sigma: Gaussian spread about a state.
        atoms: Torsion reference atoms (A in the previous repeat unit, D in
            the next), as variant atom indices; None when unknown.
    """
    kind: str = "free"
    states: Tuple[float, ...] = ()
    weights: Tuple[float, ...] = ()
    sigma: float = 0.0
    atoms: Optional[Tuple[int, int]] = None

    @staticmethod
    def planar(target: float, atoms=None,
               sigma: float = PLANAR_SIGMA) -> "JunctionTorsion":
        """Planar junction at ``target`` deg (amide, ester, ...)."""
        target = (float(target) + 180.0) % 360.0 - 180.0
        if target == -180.0:
            target = 180.0
        return JunctionTorsion("planar", (target,), (1.0,), float(sigma),
                               atoms)

    @staticmethod
    def conjugated(target: float, atoms=None) -> "JunctionTorsion":
        """Planar s-trans junction between two double bonds."""
        return JunctionTorsion.planar(target, atoms, CONJUGATED_SIGMA)

    @staticmethod
    def ris(atoms=None) -> "JunctionTorsion":
        return JunctionTorsion(
            "ris", tuple(s for s, _ in RIS_STATES),
            tuple(w for _, w in RIS_STATES), RIS_SIGMA, atoms)

    @property
    def is_free(self) -> bool:
        return self.kind == "free" or not self.states

    def sample(self, rng: np.random.Generator) -> float:
        """One torsion (radians)."""
        if self.is_free:
            return float(rng.uniform(0, 2 * np.pi))
        return float(self.sample_many(rng, 1)[0])

    def sample_many(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` torsions (radians)."""
        if self.is_free:
            return rng.uniform(0.0, 2.0 * np.pi, n)
        if len(self.states) == 1:
            centre = np.full(n, self.states[0])
        else:
            cumulative = np.cumsum(self.weights)
            idx = np.searchsorted(cumulative,
                                  rng.uniform(0, cumulative[-1], n),
                                  side="right")
            centre = np.asarray(self.states)[np.minimum(idx,
                                                        len(self.states) - 1)]
        return np.radians(centre + self.sigma * rng.standard_normal(n))

    def ordered(self, free_order: Tuple[float, ...]) -> Tuple[float, ...]:
        """
        Torsions (deg) for deterministic placement, most likely first:
        ``free_order`` for free and sp3-sp3 junctions (trans first); for a
        planar junction its state, then up to 30 deg either side in 5 deg
        steps, then the rest of ``free_order`` nearest the state first
        (the cis form last).
        """
        if self.kind != "planar" or not self.states:
            return free_order
        target = self.states[0]
        near = [target] + [target + s * d for d in range(5, 35, 5)
                           for s in (1, -1)]

        def gap(t: float) -> float:
            return abs((t - target + 180.0) % 360.0 - 180.0)

        rest = sorted((t for t in free_order if gap(t) > 30.0 + 1e-9),
                      key=lambda t: (gap(t), t))
        return tuple(near) + tuple(rest)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "states": list(self.states),
                "weights": list(self.weights), "sigma": self.sigma,
                "atoms": None if self.atoms is None else list(self.atoms)}

    @staticmethod
    def from_dict(data: Optional[Dict[str, Any]]) -> "JunctionTorsion":
        if not data:
            return FREE
        atoms = data.get("atoms")
        return JunctionTorsion(
            data.get("kind", "free"),
            tuple(float(x) for x in data.get("states") or ()),
            tuple(float(x) for x in data.get("weights") or ()),
            float(data.get("sigma", 0.0)),
            None if atoms is None else (int(atoms[0]), int(atoms[1])))


#: Uniform junction torsion.
FREE = JunctionTorsion()
