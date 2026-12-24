"""Tests for packing strategies, the registry, and BoxPacker (stage 3)."""

from pathlib import Path

import numpy as np
import pytest

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
from AutoPoly.pipeline.packer import BoxPacker
from AutoPoly.packing import (
    PlacementStrategy,
    PackingContext,
    get_strategy,
    register_strategy,
    registered_strategies,
)
from AutoPoly.packing import CutAbove, CutBelow, NanocompositePacking, PackingError
from AutoPoly.packing.base import BoxSpec
from AutoPoly.packing.nanocomposite import NanocompositeMCStrategy
from AutoPoly.packing.on_substrate import compute_auto_box_size
from AutoPoly.models.molecule import Molecule
from AutoPoly.models.polymer import Polymer
from AutoPoly.core.system import System
from AutoPoly.pipeline.typing import UnitTyper
from AutoPoly.pipeline.units import UnitLibrary, UnitSpec

PE_SEQUENCE = ["CC[*]", "[*]CC[*]", "[*]CC"]


def _library(**kwargs):
    defaults = dict(
        force_field="oplsaa",
        units=[
            UnitSpec(id="poly_1", kind="polymer", lt_file="poly_1.lt",
                     topology="linear", n_monomers=10, radius=12.0),
            UnitSpec(id="poly_2", kind="polymer", lt_file="poly_2.lt",
                     topology="linear", n_monomers=10, radius=12.0),
            UnitSpec(id="water", kind="molecule", lt_file="water.lt", count=5,
                     radius=3.0),
        ],
        monomer_files=["monomer_0_0le.lt", "water.lt"],
        build_config={"offset": 4.0},
    )
    defaults.update(kwargs)
    return UnitLibrary(**defaults)


def _ctx(library, **kwargs):
    return PackingContext(units=library, box=BoxSpec(), **kwargs)


class TestRegistry:
    def test_builtins_registered(self):
        assert "grid" in registered_strategies()
        assert "mc_random" in registered_strategies()

    def test_get_strategy_returns_instance(self):
        strategy = get_strategy("grid")
        assert isinstance(strategy, PlacementStrategy)
        assert strategy.name == "grid"

    def test_unknown_strategy_raises_with_names(self):
        with pytest.raises(ValidationError, match="grid"):
            get_strategy("does_not_exist")

    def test_register_custom_strategy(self):
        class NullStrategy(PlacementStrategy):
            name = "null_test"

            def place(self, ctx):
                from AutoPoly.packing.base import PlacementResult, symmetric_bounds
                return PlacementResult(records=[], box_bounds=symmetric_bounds(10.0))

        register_strategy("null_test", NullStrategy)
        assert "null_test" in registered_strategies()
        result = get_strategy("null_test").place(_ctx(_library()))
        assert result.records == []

    def test_reserved_names_rejected(self):
        class Bad(PlacementStrategy):
            name = "grafted_surface"

            def place(self, ctx):
                raise NotImplementedError

        with pytest.raises(ValidationError, match="reserved"):
            register_strategy("grafted_surface", Bad)

    def test_non_strategy_class_rejected(self):
        with pytest.raises(ValidationError, match="PlacementStrategy"):
            register_strategy("not_a_strategy", dict)


class TestGridStrategy:
    def test_grid_placements(self):
        library = _library()
        result = get_strategy("grid").place(_ctx(library))

        # 2 polymers + 5 waters = 7 instances
        assert len(result.records) == 7
        names = [r.instance_name for r in result.records]
        assert names == [
            "polymer_1", "polymer_2",
            "molecule_1", "molecule_2", "molecule_3", "molecule_4", "molecule_5",
        ]
        # Polymers instantiate their poly class
        assert result.records[0].lt_command.startswith("polymer_1 = new poly_1")
        # Grid layout stays in the z=0 plane
        for record in result.records:
            assert record.lt_command.rstrip().endswith(")")
            coords = record.lt_command.split(".move(")[1].rstrip(")").split(",")
            assert float(coords[2]) == 0.0

    def test_grid_box_bounds_symmetric(self):
        result = get_strategy("grid").place(_ctx(_library()))
        for lo, hi in result.box_bounds:
            assert lo == -hi
            assert hi > 0

    def test_grid_requested_box_size(self):
        library = _library()
        ctx = PackingContext(
            units=library, box=BoxSpec(requested_box_size=100.0)
        )
        result = get_strategy("grid").place(ctx)
        assert result.box_bounds[0] == (-50.0, 50.0)

    def test_grid_ignores_rng_seed(self):
        library = _library()
        base = get_strategy("grid").place(_ctx(library))
        seeded = get_strategy("grid").place(_ctx(library, rng_seed=123))
        assert [r.lt_command for r in seeded.records] == [
            r.lt_command for r in base.records
        ]


def _assert_numpy_state_equal(before, after):
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.fixture(scope="module")
def melt_library(tmp_path_factory):
    """Typed units of 2 PE chains (DOP 10, MC-grown) + 5 ethanol molecules."""
    out = tmp_path_factory.mktemp("melt")
    system = System(out=str(out))
    poly = Polymer(chain_num=2, sequence=["CC[*]"] + ["[*]CC[*]"] * 8
                   + ["[*]CC"], tacticity="syndiotactic")
    ethanol = Molecule(Count=5, Smiles="CCO", Name="ethanol")
    geom = GeometryBuilder(system, "melt", GeometryConfig(rng_seed=3)).build(
        [poly, ethanol])
    return UnitTyper(geom.dir, "oplsaa").type()


def _melt_atoms(library, result):
    """Placed atom coordinates per record (rigid placements only)."""
    from AutoPoly.pipeline.unit_coords import read_xyz, rotation_matrix
    import re

    cmd = re.compile(r"^(\S+) = new (\S+?)(?:\.rot\(([^)]*)\))?"
                     r"(?:\.move\(([^)]*)\))?$")
    units = {u.id: u for u in library.units}
    out = []
    for rec in result.records:
        unit = units[rec.unit_id]
        m = cmd.match(rec.lt_command)
        assert m, rec.lt_command
        if m.group(2) != unit.class_name:     # regrown in the box
            continue
        _, xyz = read_xyz(Path(library.source_dir) / unit.coords_file)
        R = np.eye(3)
        if m.group(3):
            a, x, y, z = map(float, m.group(3).split(","))
            R = rotation_matrix(a, (x, y, z))
        out.append(xyz @ R.T + np.array([float(v) for v in
                                         m.group(4).split(",")]))
    return out


class TestRandomMCStrategy:
    """"mc_random": atom-level random packing (the nanocomposite engine)."""

    def test_placements_box_and_clearances(self, melt_library):
        result = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=42))

        # unit order (placement went largest first)
        assert [r.instance_name for r in result.records] == [
            "polymer_1", "polymer_2",
            "molecule_1", "molecule_2", "molecule_3", "molecule_4",
            "molecule_5",
        ]
        assert result.records[0].lt_command.startswith(
            ("polymer_1 = new poly_1", "polymer_1 = new poly_1__polymer_1"))
        # periodic box sized by mass at the default 0.35 g/cm^3
        report = result.report
        assert report["box"]["sizing"] == "initial_density 0.35 g/cm^3"
        mass = sum(u.mass * u.count for u in melt_library.units)
        side = (mass / 0.35 / 0.602214076) ** (1 / 3)
        for lo, hi in result.box_bounds:
            assert (lo, hi) == pytest.approx((-side / 2, side / 2))
        assert report["min_distance"]["matrix_matrix"] >= 1.2
        assert report["pbc_checked"]

    def test_seed_reproducibility(self, melt_library):
        r1 = get_strategy("mc_random").place(_ctx(melt_library, rng_seed=123))
        r2 = get_strategy("mc_random").place(_ctx(melt_library, rng_seed=123))
        r3 = get_strategy("mc_random").place(_ctx(melt_library, rng_seed=124))
        commands = [r.lt_command for r in r1.records]
        assert commands == [r.lt_command for r in r2.records]
        assert commands != [r.lt_command for r in r3.records]

    def test_seeded_placement_does_not_touch_global_rng(self, melt_library):
        np.random.seed(2468)
        before = np.random.get_state()
        get_strategy("mc_random").place(_ctx(melt_library, rng_seed=123))
        _assert_numpy_state_equal(before, np.random.get_state())

    def test_requested_box_size_and_dims(self, melt_library):
        ctx = PackingContext(units=melt_library,
                             box=BoxSpec(requested_box_size=60.0), rng_seed=1)
        result = get_strategy("mc_random").place(ctx)
        assert result.box_bounds == ((-30.0, 30.0),) * 3
        ctx = PackingContext(units=melt_library, rng_seed=1,
                             box=BoxSpec(box_dims=(50.0, None, 70.0),
                                         requested_box_size=60.0))
        result = get_strategy("mc_random").place(ctx)
        assert result.box_bounds == ((-25.0, 25.0), (-30.0, 30.0),
                                     (-35.0, 35.0))

    def test_explicit_monomer_density_can_only_enlarge_the_box(
            self, melt_library):
        result = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=1, monomer_density=0.002))
        # 2 x 10 monomers + 5 molecules
        side = (25 / 0.002) ** (1 / 3)
        assert result.box_bounds[0] == pytest.approx((-side / 2, side / 2))
        assert result.report["box"]["sizing"].startswith("monomer_density")
        # the old default (about 4 g/cm^3 for PE) does not shrink it
        default = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=1))
        dense = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=1, monomer_density=0.085))
        assert dense.box_bounds == default.box_bounds
        assert dense.report["box"]["sizing"] == "initial_density 0.35 g/cm^3"

    def test_explicit_mc_max_attempts(self, melt_library):
        result = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=1, mc_max_attempts=123))
        assert result.report["config"]["max_attempts"] == 123
        result = get_strategy("mc_random").place(_ctx(melt_library,
                                                      rng_seed=1))
        assert result.report["config"]["max_attempts"] == \
            NanocompositePacking().max_attempts

    def test_same_engine_as_nanocomposite_mc(self, melt_library):
        a = get_strategy("mc_random").place(_ctx(melt_library, rng_seed=9))
        b = get_strategy("nanocomposite_mc").place(
            _ctx(melt_library, rng_seed=9))
        assert [r.lt_command for r in a.records] == \
            [r.lt_command for r in b.records]

    def test_no_atom_overlaps(self, melt_library):
        """Exact minimum-image check of the rigid placements."""
        result = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=5))
        lengths = np.array([hi - lo for lo, hi in result.box_bounds])
        bodies = _melt_atoms(melt_library, result)
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                d = bodies[i][:, None, :] - bodies[j][None, :, :]
                d -= lengths * np.round(d / lengths)
                assert np.sqrt((d ** 2).sum(-1)).min() > 1.19

    def test_subtract_whole_instances(self, melt_library):
        result = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=11, subtract=[CutAbove(z=1000.0)]))
        assert len(result.records) == 7
        assert result.report["subtract"] == {"removed": [], "kept": 7}
        result = get_strategy("mc_random").place(
            _ctx(melt_library, rng_seed=11, subtract=[CutBelow(z=1000.0)]))
        assert result.records == []
        assert len(result.report["subtract"]["removed"]) == 7

    def test_conservative_carve_sees_atoms_across_the_boundary(self):
        """An instance wrapping through z = +-L/2 is carved at both ends."""
        from AutoPoly.packing.nanocomposite import _Body

        body = _Body("u", "polymer_1", "poly_1",
                     np.array([[0.0, 0.0, 17.0], [0.0, 0.0, 21.0]]),
                     ["C", "C"], False)
        lo, lengths = np.full(3, -20.0), np.full(3, 40.0)
        carve = NanocompositeMCStrategy._carve
        # centroid z = 19: outside CutBelow(-15) ...
        assert carve([body], [CutBelow(z=-15.0)], lo, lengths) == [body]
        # ... but its second atom sits at z = -19 in the box
        assert carve([body], [CutBelow(z=-15.0, conservative=True)],
                     lo, lengths) == []

    def test_voxel_grid_size_is_capped(self):
        from AutoPoly.packing.nanocomposite import MAX_VOXELS

        cfg = NanocompositePacking()
        small = np.array([40.0, 40.0, 40.0])
        assert NanocompositeMCStrategy._voxel_spacing(small, cfg) == \
            cfg.voxel_size
        large = np.array([300.0, 250.0, 200.0])
        spacing = NanocompositeMCStrategy._voxel_spacing(large, cfg)
        assert spacing > cfg.voxel_size
        assert np.prod(np.ceil(large / spacing)) <= MAX_VOXELS

    def test_box_without_coordinate_files_is_refused(self):
        """Hand-made manifests (no stage-2 coordinates) cannot be placed."""
        with pytest.raises(ValidationError, match="build directory"):
            get_strategy("mc_random").place(_ctx(_library(), rng_seed=1))


@pytest.fixture(scope="module")
def straight(tmp_path_factory):
    """Typed unit of one straight PE chain (DOP 30, deterministic)."""
    out = tmp_path_factory.mktemp("straight")
    system = System(out=str(out))
    poly = Polymer(chain_num=1, sequence=["CC[*]"] + ["[*]CC[*]"] * 28
                   + ["[*]CC"], tacticity="syndiotactic")
    geom = GeometryBuilder(system, "straight", GeometryConfig(
        use_mc_chain_growth=False)).build([poly])
    return UnitTyper(geom.dir, "oplsaa").type()


class TestLongChains:
    """Chains wider than the box are placed or regrown, not refused."""

    def test_placed_in_a_small_box(self, straight):
        """About 77 A long in a 30 A box: placed rigidly where it misses
        its own periodic images, else regrown (no more refusal)."""
        ctx = PackingContext(units=straight, rng_seed=4,
                             box=BoxSpec(requested_box_size=30.0))
        result = get_strategy("mc_random").place(ctx)
        assert len(result.records) == 1
        assert result.report["intrachain"]["overlapping_chains"] == 0

    def test_regrown_in_a_small_box(self, straight):
        ctx = PackingContext(
            units=straight, rng_seed=4, box=BoxSpec(requested_box_size=30.0),
            nanocomposite=NanocompositePacking(matrix_placement="regrow"))
        result = get_strategy("mc_random").place(ctx)
        assert result.report["regrown_chains"] == ["polymer_1"]
        tilt = result.report["regrowth_tilt_deg"]
        assert tilt["junctions"] == 29 and tilt["max"] <= 35.0
        assert result.records[0].lt_command == \
            "polymer_1 = new poly_1__polymer_1"
        assert "poly_1__polymer_1.lt" in result.extra_lt_files
        assert result.report["intrachain"]["overlapping_chains"] == 0

    def test_rigid_mode_refuses_it(self, straight):
        ctx = PackingContext(
            units=straight, rng_seed=4, box=BoxSpec(requested_box_size=30.0),
            nanocomposite=NanocompositePacking(matrix_placement="rigid"))
        with pytest.raises(PackingError, match="spans more than twice"):
            get_strategy("mc_random").place(ctx)


class TestOnSubstrateBoxSize:
    def test_box_size_formula(self):
        """Film lateral box = max(density, chain-length, packing-volume)."""
        library = _library()
        ctx = _ctx(library)
        box = compute_auto_box_size(ctx)

        # density: 2*10 monomers + 5 waters = 25 particles at 0.085/A^3
        from AutoPoly.mc import calculate_box_size
        density_box = calculate_box_size(25, 0.085)
        # chain length: 10^0.6 * 4.0 * 3.0
        chain_box = 10**0.6 * 4.0 * 3.0
        # packing: (2*(4/3)pi*12^3 + 5*(4/3)pi*27)/0.3)^(1/3)
        volume = 2 * (4/3) * np.pi * 12.0**3 + 5 * (4/3) * np.pi * 3.0**3
        packing_box = (volume / 0.3) ** (1/3)

        assert box == pytest.approx(max(density_box, chain_box, packing_box))


class TestBoxPacker:
    def _build_units(self, tmp_path, ff="oplsaa"):
        system = System(out=str(tmp_path / "out"))
        poly = Polymer(chain_num=2, sequence=PE_SEQUENCE, tacticity="syndiotactic")
        config = GeometryConfig(use_mc_chain_growth=False)
        geom = GeometryBuilder(system, "proj", config).build([poly])
        library = UnitTyper(geom.dir, ff).type()
        return system, library

    def test_system_lt_layout(self, tmp_path):
        system, library = self._build_units(tmp_path)
        result = BoxPacker(
            system, "proj", strategy="mc_random",
            rng_seed=5, run_moltemplate=False,
            box_dims=(40.0, 40.0, 40.0),
        ).pack(library)

        moltemplate_dir = tmp_path / "out" / "proj" / "moltemplate"
        system_lt = moltemplate_dir / "system.lt"
        assert system_lt.is_file()
        content = system_lt.read_text()
        assert 'import "oplsaa.lt"' in content
        assert 'import "poly_1.lt"' in content
        assert 'import "poly_2.lt"' in content
        assert 'write_once("Data Boundary")' in content
        # FF subset + copied monomer files present
        assert (moltemplate_dir / "oplsaa.lt").is_file()
        for f in library.monomer_files:
            assert (moltemplate_dir / f).is_file()
        assert len(result.records) == 2

    def test_pack_from_build_dir_path(self, tmp_path):
        system, library = self._build_units(tmp_path)
        BoxPacker(
            system, "proj", strategy="grid", run_moltemplate=False
        ).pack(library.source_dir)

        moltemplate_dir = tmp_path / "out" / "proj" / "moltemplate"
        assert (moltemplate_dir / "system.lt").is_file()

    def test_unknown_strategy_raises(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        with pytest.raises(ValidationError, match="Unknown packing strategy"):
            BoxPacker(system, "proj", strategy="nope")

    def test_grid_strategy_pack(self, tmp_path):
        system, library = self._build_units(tmp_path)
        result = BoxPacker(
            system, "proj", strategy="grid", run_moltemplate=False
        ).pack(library)
        names = [r.instance_name for r in result.records]
        assert names == ["polymer_1", "polymer_2"]

    def test_missing_monomer_file_detected(self, tmp_path):
        system, library = self._build_units(tmp_path)
        # Remove one referenced monomer file from the build dir
        import os
        victim = os.path.join(library.source_dir, library.monomer_files[0])
        os.remove(victim)
        with pytest.raises(ValidationError, match="missing"):
            BoxPacker(system, "proj", run_moltemplate=False).pack(library)


class TestPrepareMoltemplateDir:
    """Regression tests for _prepare_moltemplate_dir with read-only sources.

    Artifact stores (e.g. m3flow) restage build/<ff>/ files read-only, and a
    small molecule is listed both in monomer_files and as a unit — the copy
    loops must not re-copy onto a read-only destination, and working copies
    must be writable for downstream in-place processing.
    """

    @staticmethod
    def _molecule_library():
        return UnitLibrary(
            force_field="oplsaa",
            units=[UnitSpec(id="ethanol", kind="molecule", lt_file="ethanol.lt",
                            count=500, radius=3.0)],
            # a molecule appears in both lists (monomer for the FF subset,
            # unit for placement)
            monomer_files=["ethanol.lt"],
            build_config={},
        )

    @staticmethod
    def _readonly_build_dir(tmp_path):
        build_dir = tmp_path / "build" / "oplsaa"
        build_dir.mkdir(parents=True)
        src = build_dir / "ethanol.lt"
        src.write_text('Ethanol inherits OPLSAA {\n}\n')
        src.chmod(0o444)
        return build_dir

    def test_readonly_molecule_lt_copied_once_writable(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        library = self._molecule_library()
        build_dir = self._readonly_build_dir(tmp_path)
        packer = BoxPacker(system, "proj", strategy="grid", run_moltemplate=False)

        # Must not raise PermissionError re-copying onto the read-only copy
        packer._prepare_moltemplate_dir(library, build_dir)

        dst = packer.moltemplate_dir / "ethanol.lt"
        assert dst.is_file()
        assert dst.read_text() == (build_dir / "ethanol.lt").read_text()
        assert dst.stat().st_mode & 0o200  # owner-writable working copy

    def test_reprepare_after_failed_pack(self, tmp_path):
        # Box-expansion retry re-prepares the dir; leftover copies must not
        # break the second attempt.
        system = System(out=str(tmp_path / "out"))
        library = self._molecule_library()
        build_dir = self._readonly_build_dir(tmp_path)
        packer = BoxPacker(system, "proj", strategy="grid", run_moltemplate=False)

        packer._prepare_moltemplate_dir(library, build_dir)
        packer._prepare_moltemplate_dir(library, build_dir)
        assert (packer.moltemplate_dir / "ethanol.lt").is_file()
