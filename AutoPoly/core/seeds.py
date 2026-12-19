#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deterministic derivation of per-stage random seeds.

The pipeline has five independent stochastic streams.  A single master seed
is split into fixed-name sub-seeds so that a stage cannot change another
stage's random numbers merely by drawing a different number of samples:

    conformer -> RDKit ETKDG embedding
    geometry  -> MC self-avoiding chain growth
    packing   -> whole-chain/molecule placement
    slab      -> built-in substrate slab construction
    tacticity -> atactic/isotactic T1-variant choices of Polymer models

Names and their order are part of the contract.  Derivation goes through
NumPy's SeedSequence with the flow index as entropy, so a sub-seed depends
only on (master, name) and never on when or how often ``seed_for`` is called.

The resulting values are positive 31-bit integers, which is the range
accepted by RDKit's ``randomSeed``.  The plan is internal to the workflow;
it is not exported from the package root and adds no dependency.

Created on 2026-12-03
"""
from typing import Dict, Optional

import numpy as np

#: Stochastic streams, in fixed derivation order.
FLOW_NAMES = ("conformer", "geometry", "packing", "slab", "tacticity")

#: Largest positive 31-bit seed (inclusive), the RDKit randomSeed range.
_MAX_SEED = 2**31 - 1


class SeedPlan:
    """
    Split one master seed into stable sub-seeds for each pipeline stream.

    Args:
        master_seed: Master seed, or None to leave every stream unseeded.
    """

    def __init__(self, master_seed: Optional[int]) -> None:
        self.master_seed = None if master_seed is None else int(master_seed)

    def seed_for(self, name: str) -> Optional[int]:
        """
        Derive the sub-seed for one named stream.

        Args:
            name: Stream name, one of :data:`FLOW_NAMES`.

        Returns:
            A positive 31-bit integer, or None when no master seed was given.

        Raises:
            ValueError: If ``name`` is not a known stream.
        """
        if name not in FLOW_NAMES:
            raise ValueError(
                f"Unknown random stream '{name}'; expected one of "
                f"{list(FLOW_NAMES)}"
            )
        if self.master_seed is None:
            return None
        entropy = int(self.master_seed) & 0xFFFFFFFF
        sequence = np.random.SeedSequence([entropy, FLOW_NAMES.index(name)])
        value = int(sequence.generate_state(1, dtype=np.uint32)[0])
        return value % _MAX_SEED + 1

    def as_dict(self) -> Dict[str, Optional[int]]:
        """Sub-seeds of every named stream."""
        return {name: self.seed_for(name) for name in FLOW_NAMES}
