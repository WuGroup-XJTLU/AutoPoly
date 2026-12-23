"""In-box chain regrowth (packing.chain_regrowth) junction geometry."""
import json

import numpy as np
import pytest

from AutoPoly import Polymer, System
from AutoPoly.packing.chain_regrowth import ChainTemplate, ObstacleAwareGrower
from AutoPoly.packing.collision_geometry import PeriodicVoxelGrid
from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
from AutoPoly.pipeline.unit_coords import chain_template_data

PEO = ["CCO[*]"] + ["[*]CCO[*]"] * 8 + ["[*]CCO"]


def _angle(a, b, c):
    u, v = a - b, c - b
    return np.degrees(np.arccos(np.clip(
        u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0)))


def _template(tmp_path, sequence):
    result = GeometryBuilder(
        System(out=str(tmp_path / "out")), "regrow",
        GeometryConfig(use_mc_chain_growth=True, rng_seed=5, conformer_seed=3),
    ).build([Polymer(chain_num=1, sequence=sequence)])
    geometry = json.loads(result.json_path.read_text())
    chain = geometry["chains"][0]
    return ChainTemplate(chain_template_data("u", chain, geometry["variants"]))


def _grow(tpl, seed=3):
    lengths = [60.0, 60.0, 60.0]
    grid = PeriodicVoxelGrid([0.0, 0.0, 0.0], lengths, 0.5)
    grower = ObstacleAwareGrower(grid, lengths)
    transforms = grower.grow(tpl, np.random.default_rng(seed))
    assert transforms is not None
    return [tpl.local(k) @ R.T + t for k, (R, t) in enumerate(transforms)]


def test_template_carries_stored_open_valences(tmp_path):
    tpl = _template(tmp_path, PEO)
    middle = tpl.info(1)
    for side in ("left", "right"):
        assert np.linalg.norm(middle["open_valence"][side]) == \
            pytest.approx(1.0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_regrown_ether_junctions_are_bent(tmp_path, seed):
    """
    The right connection atom of a PEO unit is the ether O, bonded to one
    atom of its own monomer.  Regrowth estimated its open valence as the
    clearest direction, which made C-O-C at every junction ~178 deg; it now
    uses the open valence stage 1 recorded from the relaxed fragment.
    """
    tpl = _template(tmp_path, PEO)
    world = _grow(tpl, seed)
    angles = []
    for k in range(tpl.n - 1):
        info = tpl.info(k)
        o = info["right"]
        (c,) = [j if i == o else i for i, j in info["bonds"] if o in (i, j)]
        nxt = world[k + 1][tpl.info(k + 1)["left"]]
        angles.append(_angle(world[k][c], world[k][o], nxt))
    assert max(angles) < 120.0 and min(angles) > 100.0, angles
