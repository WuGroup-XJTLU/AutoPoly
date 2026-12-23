# -*- coding: utf-8 -*-
"""Tests for the generate() convenience function."""

import random
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from AutoPoly.core.exceptions import WorkflowError
from AutoPoly.core.seeds import SeedPlan
from AutoPoly.models.polymer import Polymer
from AutoPoly.packing import NanocompositePacking, SubstrateSpec
from AutoPoly.pipeline.geometry import GeometryConfig
from AutoPoly.pipeline.workflow import generate


@pytest.fixture
def mock_system():
    system = MagicMock()
    system.get_folder_path.return_value = "/tmp/autopoly_test"
    return system


@pytest.fixture
def stages():
    """Mock the three pipeline stages in the workflow module."""
    with patch("AutoPoly.pipeline.workflow.GeometryBuilder") as geometry_cls, \
         patch("AutoPoly.pipeline.workflow.UnitTyper") as typer_cls, \
         patch("AutoPoly.pipeline.workflow.BoxPacker") as packer_cls:
        geometry = geometry_cls.return_value
        geometry_result = geometry.build.return_value
        units = typer_cls.return_value.type.return_value
        pack_result = packer_cls.return_value.pack.return_value
        yield {
            "geometry_cls": geometry_cls,
            "typer_cls": typer_cls,
            "packer_cls": packer_cls,
            "geometry": geometry,
            "geometry_result": geometry_result,
            "units": units,
            "pack_result": pack_result,
        }


class TestGenerateWiring:
    """Test that generate() wires the three stages together correctly."""

    def test_runs_stages_in_order(self, mock_system, stages):
        models = [MagicMock()]
        result = generate(mock_system, "peo", models, force_field="oplsaa")

        # Stage 1: geometry built from the models (no substrate models)
        stages["geometry_cls"].assert_called_once()
        stages["geometry"].build.assert_called_once_with(
            models, substrate_models=[]
        )

        # Stage 2: typing runs on the stage-1 geometry dir with the force field
        stages["typer_cls"].assert_called_once_with(
            stages["geometry_result"].dir, "oplsaa", typer_options=None
        )

        # Stage 3: packing consumes the stage-2 units
        stages["packer_cls"].return_value.pack.assert_called_once_with(stages["units"])

        # The packing result is returned to the caller
        assert result is stages["pack_result"]

    def test_passes_parameters_to_packer(self, mock_system, stages):
        generate(
            mock_system,
            "peo",
            [MagicMock()],
            force_field="gaff2",
            strategy="grid",
            box_size=50.0,
            mc_max_attempts=500,
            monomer_density=0.05,
            rng_seed=42,
            run_moltemplate=False,
        )

        stages["packer_cls"].assert_called_once_with(
            mock_system,
            "peo",
            strategy="grid",
            box_size=50.0,
            mc_max_attempts=500,
            monomer_density=0.05,
            rng_seed=SeedPlan(42).seed_for("packing"),
            run_moltemplate=False,
            substrate=None,
            subtract=None,
            box_dims=None,
        )

    def test_default_parameters(self, mock_system, stages):
        generate(mock_system, "peo", [MagicMock()])

        stages["packer_cls"].assert_called_once_with(
            mock_system,
            "peo",
            strategy="mc_random",
            box_size=None,
            mc_max_attempts=10000,
            monomer_density=0.085,
            rng_seed=None,
            run_moltemplate=True,
            substrate=None,
            subtract=None,
            box_dims=None,
        )

    def test_extra_parameters_forwarded(self, mock_system, stages):
        generate(mock_system, "peo", [MagicMock()],
                 extra_parameters=["ct_ct_cy.lt"])

        kwargs = stages["packer_cls"].call_args.kwargs
        assert kwargs["extra_parameters"] == ["ct_ct_cy.lt"]

    def test_geometry_config_forwarded(self, mock_system, stages):
        config = MagicMock()
        generate(mock_system, "peo", [MagicMock()], geometry_config=config)

        stages["geometry_cls"].assert_called_once_with(
            mock_system, "peo", config=config
        )


class TestSeedPlan:
    """Fixed-name derivation of stage sub-seeds from one master seed."""

    def test_stable_and_positive_31_bit(self):
        first = SeedPlan(2026)
        second = SeedPlan(2026)
        assert first.as_dict() == second.as_dict()
        assert first.seed_for("geometry") == first.seed_for("geometry")
        for seed in first.as_dict().values():
            assert isinstance(seed, int)
            assert 1 <= seed <= 2**31 - 1

    def test_streams_are_independent_and_master_dependent(self):
        seeds = SeedPlan(2026).as_dict()
        assert set(seeds) == {"conformer", "geometry", "packing", "slab",
                              "tacticity"}
        assert len(set(seeds.values())) == len(seeds)
        other = SeedPlan(2027).as_dict()
        assert all(other[name] != seeds[name] for name in seeds)

    def test_none_master_yields_none(self):
        plan = SeedPlan(None)
        assert plan.seed_for("packing") is None
        assert set(plan.as_dict().values()) == {None}

    def test_unknown_stream_rejected(self):
        with pytest.raises(ValueError, match="Unknown random stream"):
            SeedPlan(1).seed_for("bogus")

    def test_appended_stream_keeps_existing_sub_seeds(self):
        """Sub-seeds depend on the flow index: appending a stream must not
        change the seeds (and outputs) of the original four."""
        plan = SeedPlan(2026)
        for index, name in enumerate(("conformer", "geometry", "packing",
                                      "slab")):
            state = np.random.SeedSequence([2026, index]).generate_state(
                1, dtype=np.uint32)[0]
            assert plan.seed_for(name) == int(state) % (2**31 - 1) + 1


class TestGenerateSeeds:
    """Master seed -> per-stage wiring in generate()."""

    def test_master_derives_geometry_and_packing(self, mock_system, stages):
        plan = SeedPlan(123)
        generate(mock_system, "peo", [MagicMock()], rng_seed=123)

        passed = stages["geometry_cls"].call_args.kwargs["config"]
        assert isinstance(passed, GeometryConfig)
        assert passed.conformer_seed == plan.seed_for("conformer")
        assert passed.rng_seed == plan.seed_for("geometry")

        assert stages["packer_cls"].call_args.kwargs["rng_seed"] == (
            plan.seed_for("packing")
        )

    def test_explicit_geometry_seeds_override_master(self, mock_system, stages):
        config = GeometryConfig(conformer_seed=5, rng_seed=6)
        generate(mock_system, "peo", [MagicMock()],
                 geometry_config=config, rng_seed=123)

        passed = stages["geometry_cls"].call_args.kwargs["config"]
        assert passed is not config
        assert passed.conformer_seed == 5
        assert passed.rng_seed == 6
        # the caller's config is not mutated
        assert config.conformer_seed == 5
        assert config.rng_seed == 6
        assert stages["packer_cls"].call_args.kwargs["rng_seed"] == (
            SeedPlan(123).seed_for("packing")
        )

    def test_master_fills_only_unset_geometry_fields(self, mock_system, stages):
        config = GeometryConfig(conformer_seed=7)
        generate(mock_system, "peo", [MagicMock()],
                 geometry_config=config, rng_seed=123)

        passed = stages["geometry_cls"].call_args.kwargs["config"]
        assert passed.conformer_seed == 7
        assert passed.rng_seed == SeedPlan(123).seed_for("geometry")
        assert config.rng_seed is None

    def test_nanocomposite_explicit_packing_seed_wins(
        self, mock_system, stages, caplog
    ):
        caplog.set_level("INFO")
        packing = NanocompositePacking(seed=7)
        generate(
            mock_system, "nc", [MagicMock()],
            rng_seed=123, strategy="nanocomposite_mc", packing=packing,
        )

        assert stages["packer_cls"].call_args.kwargs["rng_seed"] == 7
        assert "packing=7" in caplog.text

    def test_no_master_keeps_old_wiring(self, mock_system, stages):
        generate(mock_system, "peo", [MagicMock()])

        assert stages["geometry_cls"].call_args.kwargs["config"] is None
        assert stages["packer_cls"].call_args.kwargs["rng_seed"] is None

    def test_no_master_forwards_mock_config_unchanged(self, mock_system, stages):
        config = MagicMock()
        generate(mock_system, "peo", [MagicMock()], geometry_config=config)
        assert stages["geometry_cls"].call_args.kwargs["config"] is config

    def test_builder_slab_seed_derived_by_default(self, mock_system, stages):
        spec = SubstrateSpec(builder="alpha_quartz", thickness=10.0, gap=3.0)
        generate(
            mock_system, "slab", [MagicMock()],
            rng_seed=123, substrate=spec,
            box_dims=(30.0, 30.0, 40.0),
        )

        passed = stages["packer_cls"].call_args.kwargs["substrate"]
        assert passed.slab_seed == SeedPlan(123).seed_for("slab")
        assert spec.slab_seed is None  # user spec untouched

        component = stages["geometry"].build.call_args.kwargs["inorganic"][0]
        assert component.spec.slab_seed == SeedPlan(123).seed_for("slab")

    def test_builder_slab_explicit_seed_preserved(self, mock_system, stages):
        spec = SubstrateSpec(builder="alpha_quartz", thickness=10.0,
                             gap=3.0, slab_seed=42)
        generate(
            mock_system, "slab", [MagicMock()],
            rng_seed=123, substrate=spec,
            box_dims=(30.0, 30.0, 40.0),
        )

        passed = stages["packer_cls"].call_args.kwargs["substrate"]
        assert passed is spec
        assert passed.slab_seed == 42

    def test_builder_slab_without_master_keeps_effective_default(
        self, mock_system, stages
    ):
        spec = SubstrateSpec(builder="alpha_quartz", thickness=10.0, gap=3.0)
        generate(
            mock_system, "slab", [MagicMock()],
            substrate=spec,
            box_dims=(30.0, 30.0, 40.0),
        )

        passed = stages["packer_cls"].call_args.kwargs["substrate"]
        assert passed is spec
        assert passed.slab_seed is None
        assert passed.effective_slab_seed == 42


class TestTacticitySeeding:
    """Atactic/isotactic choices are re-drawn from the master seed."""

    SEQ = ["CC(c1ccccc1)[*]"] + ["[*]CC([*])c1ccccc1"] * 10 + [
        "[*]CC(c1ccccc1)"]

    def _built_models(self, stages):
        return stages["geometry"].build.call_args.args[0]

    def test_set_sequence_rng_is_reproducible(self):
        poly = Polymer(chain_num=3, sequence=self.SEQ, tacticity="atactic")
        poly.set_Sequence(rng=random.Random(5))
        first = [list(c) for c in poly.tacticity_set]
        poly.set_Sequence(rng=random.Random(5))
        assert poly.tacticity_set == first

    def test_master_seed_redraws_on_copies(self, mock_system, stages):
        poly = Polymer(chain_num=3, sequence=self.SEQ, tacticity="atactic")
        original = [list(c) for c in poly.tacticity_set]

        generate(mock_system, "ps", [poly], rng_seed=11)
        built_a = self._built_models(stages)[0]
        generate(mock_system, "ps", [poly], rng_seed=11)
        built_b = self._built_models(stages)[0]
        generate(mock_system, "ps", [poly], rng_seed=12)
        built_c = self._built_models(stages)[0]

        assert built_a is not poly
        assert poly.tacticity_set == original
        assert built_a.tacticity_set == built_b.tacticity_set
        assert built_a.sequenceSet == built_b.sequenceSet
        assert built_a.tacticity_set != built_c.tacticity_set

    def test_isotactic_chirality_seeded(self, mock_system, stages):
        for master in range(4):
            first = Polymer(chain_num=1, sequence=self.SEQ,
                            tacticity="isotactic")
            second = Polymer(chain_num=1, sequence=self.SEQ,
                             tacticity="isotactic")
            # construction-time (global random) draws disagree
            second._isotactic_use_t1 = not first._isotactic_use_t1
            generate(mock_system, "ps", [first], rng_seed=master)
            built_first = self._built_models(stages)[0]
            generate(mock_system, "ps", [second], rng_seed=master)
            built_second = self._built_models(stages)[0]
            assert built_first.tacticity_set == built_second.tacticity_set

    def test_syndiotactic_and_unseeded_models_untouched(
        self, mock_system, stages
    ):
        syndio = Polymer(chain_num=1, sequence=self.SEQ,
                         tacticity="syndiotactic")
        generate(mock_system, "ps", [syndio], rng_seed=3)
        assert self._built_models(stages)[0] is syndio
        atactic = Polymer(chain_num=1, sequence=self.SEQ, tacticity="atactic")
        generate(mock_system, "ps", [atactic])
        assert self._built_models(stages)[0] is atactic


class TestGenerateErrors:
    """Test error handling."""

    def test_stage_failure_wrapped_in_workflow_error(self, mock_system, stages):
        stages["geometry"].build.side_effect = ValueError("bad SMILES")

        with pytest.raises(WorkflowError, match="bad SMILES"):
            generate(mock_system, "peo", [MagicMock()])

    def test_invalid_force_field_raises(self, mock_system, stages):
        from AutoPoly.core.exceptions import ValidationError
        stages["typer_cls"].side_effect = ValidationError("Invalid force field 'bogus'")

        with pytest.raises(WorkflowError, match="Invalid force field"):
            generate(mock_system, "peo", [MagicMock()], force_field="bogus")
