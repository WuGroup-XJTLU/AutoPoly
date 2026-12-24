#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Default box-packing strategy "mc_random": atom-level random placement.

Every polymer chain and molecule instance gets a random rigid-body
placement in a periodic box; all its atoms must keep a clearance from the
atoms already placed (minimum image, voxel grid + exact final check).
Chains that do not fit as rigid bodies are regrown monomer by monomer in
the box around the obstacles, and an instance that cannot be placed is an
error (no fallback to overlapping positions).  The engine is the one of
the nanocomposite strategy (nanocomposite.py), which also places
nanoparticle fillers; configure it with
``packing=NanocompositePacking(...)`` (box density, clearances, attempts).

Earlier releases placed each instance as a whole bounding sphere in a
non-periodic box, with a grid fallback; coiled chains of a melt could not
interpenetrate, so dense or large systems failed (see the CHANGELOG).

Created on 2026-07-30
@author: zwu
"""
from .nanocomposite import NanocompositeMCStrategy


class RandomMCStrategy(NanocompositeMCStrategy):
    """Atom-level random packing (the default strategy, "mc_random")."""

    name = "mc_random"
