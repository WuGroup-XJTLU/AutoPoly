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


def test_tilt_levels_escalate_up_to_max_tilt():
    levels = ObstacleAwareGrower._tilt_levels(np.radians(35.0))
    assert [(None if s is None else round(np.degrees(s), 6),
             round(np.degrees(c), 6)) for s, c in levels] == \
        [(4.0, 12.0), (None, 20.0), (None, 35.0)]
    levels = ObstacleAwareGrower._tilt_levels(np.radians(15.0))
    assert [round(np.degrees(c), 6) for _, c in levels] == [12.0, 15.0]
    assert ObstacleAwareGrower._tilt_levels(0.0) == [(None, 0.0)]


def test_thermal_tilts_are_gaussian_and_capped():
    from AutoPoly.packing.chain_regrowth import _tilt_rotations

    axis = np.array([0.3, -0.5, 0.8])
    axis /= np.linalg.norm(axis)
    rots, theta = _tilt_rotations(axis, np.radians(12.0), 20000,
                                  np.random.default_rng(1),
                                  sigma=np.radians(4.0), identity_first=False)
    deg = np.degrees(theta)
    assert deg.max() <= 12.0 + 1e-9
    # 2D Gaussian (4 deg per component): Rayleigh mean 4*sqrt(pi/2)
    assert deg.mean() == pytest.approx(4.0 * np.sqrt(np.pi / 2), abs=0.15)
    # rotations about axes perpendicular to the bond tilt it by theta
    tilted = rots @ axis
    assert np.degrees(np.arccos(np.clip(tilted @ axis, -1, 1))) == \
        pytest.approx(deg, abs=1e-6)


def test_free_regrowth_keeps_junctions_untilted(tmp_path):
    """In an empty box every junction fits at the first, thermal, level."""
    tpl = _template(tmp_path, PEO)
    lengths = [60.0, 60.0, 60.0]
    grower = ObstacleAwareGrower(
        PeriodicVoxelGrid([0.0, 0.0, 0.0], lengths, 0.5), lengths)
    assert grower.grow(tpl, np.random.default_rng(4)) is not None
    assert len(grower.tilts) == tpl.n
    assert max(grower.tilts) <= 12.0
