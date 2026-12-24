#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regression tests for issues exposed by running the built
film-on-substrate systems through LAMMPS:

1. system.in.init hybrid styles with zero records in system.data must be
   patched to 'none' (LAMMPS aborts on unused hybrid sub-styles).
2. Substrate runs must emit a ready-to-run in.run (frozen slab, film
   temperature compute).
"""

import pytest

from AutoPoly import System, Polymer, generate
from AutoPoly.packing import SubstrateSpec
from AutoPoly.pipeline.geometry import GeometryConfig

PE_SEQUENCE = ["CC[*]", "[*]CC[*]", "[*]CC"]


@pytest.mark.integration
class TestRunScriptAndStylePatching:
    def test_run_script_and_improper_patch(self, tmp_path):
        system = System(out=str(tmp_path / "out"))
        film = Polymer(chain_num=1, sequence=PE_SEQUENCE)
        spec = SubstrateSpec(builder="alpha_quartz", thickness=12.0,
                             gap=3.0)
        generate(
            system, "pe_q", [film], force_field="gaff",
            substrate=spec,
            box_dims=(30.0, 34.0, 50.0),
            geometry_config=GeometryConfig(use_mc_chain_growth=False),
            rng_seed=3,
        )
        proj = tmp_path / "out" / "pe_q"

        # in.run generated with frozen slab + film temperature compute
        run = (proj / "in.run").read_text()
        assert "group           slab molecule 1" in run
        assert "compute         tfilm film temp" in run
        assert "fix             freeze slab setforce" in run
        assert "thermo_modify   temp tfilm" in run

        # PE has no impropers: hybrid cvff patched to none
        init = (proj / "system.in.init").read_text()
        assert "improper_style  none" in init
        assert "improper_style  hybrid cvff" not in init
        # bonds/angles/dihedrals exist for PE: styles untouched
        assert "bond_style      hybrid harmonic" in init


class TestStylePatchingSettings:
    def test_unused_coeff_lines_are_commented_out(self, tmp_path):
        """
        moltemplate writes a coefficient line for every rule in the
        parameter file. When a hybrid style is patched to 'none', leftover
        '<kind>_coeff' lines would abort LAMMPS ('Improper_coeff command
        before improper_style is defined'), so they are commented out.
        """
        from types import SimpleNamespace

        from AutoPoly.pipeline.packer import BoxPacker

        (tmp_path / "system.data").write_text(
            "LAMMPS data\n\n 10 atoms\n 9 bonds\n 0 impropers\n\n"
            " 1 improper types\n")
        (tmp_path / "system.in.init").write_text(
            "bond_style      hybrid harmonic\n"
            "improper_style  hybrid cvff\n")
        (tmp_path / "system.in.settings").write_text(
            "bond_coeff 1 harmonic 300.0 1.5\n"
            "improper_coeff 1 cvff 1.1 -1 2    # comment\n")
        packer = SimpleNamespace(moltemplate_dir=tmp_path,
                                 _STYLE_KINDS=BoxPacker._STYLE_KINDS)
        BoxPacker._patch_in_init_styles(packer)

        init = (tmp_path / "system.in.init").read_text()
        assert "improper_style  none" in init
        assert "bond_style      hybrid harmonic" in init
        settings = (tmp_path / "system.in.settings").read_text().splitlines()
        assert settings[0] == "bond_coeff 1 harmonic 300.0 1.5"
        assert settings[1].startswith("# improper_coeff 1 cvff")
