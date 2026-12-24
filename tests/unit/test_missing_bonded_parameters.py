#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bonded terms a table force field has no parameters for.

A bond without a "By Type" rule makes moltemplate fail (its message is
turned into one naming the atom types and bond classes); an angle without
one is refused; a dihedral without one is a warning.  Users supply the
missing parameters as extra_parameters .lt files.
"""

import logging
import re

import pytest

from AutoPoly.core.exceptions import ValidationError, WorkflowError
from AutoPoly.pipeline.packer import BoxPacker, moltemplate_failure_reason

# bonds_by_type.py's stderr for PVDF under OPLS-AA (no CT-CF bond)
NO_BOND_STDERR = """\
Looking up bond types according to atom type
bonds_by_type.py v0.13.0 2020-11-04

Error: No bond types defined for the bond between
       atoms $/atom:polymer_1/monomer[0]/C1 (type @/atom:OPLSAA/56_bCT_aCT_dCT_iCT)
         and $/atom:polymer_1/monomer[0]/C2 (type @/atom:OPLSAA/962_bCF_aCF_dCF_iCF)

       (If you are using a force field, then it probably means that you made a
        mistake choosing at least one of these two @atom types from the list
        of available atom types supplied by the force field.  To fix it, edit
        the corresponding lines in the "Data Atoms" section of your LT file.)
"""

# The CT-CT-CY angle OPLS-AA lacks (ethylcyclopropane, poly(vinyl
# cyclopropane)); the values are placeholders, distinct from any in oplsaa.lt
CT_CT_CY_LT = """\
OPLSAA {
  write_once("In Settings") {
    angle_coeff @angle:CT_CT_CY 61.23 109.87
  }
  write_once("Data Angles By Type") {
    @angle:CT_CT_CY @atom:*_b*_aCT*_d*_i* @atom:*_b*_aCT*_d*_i* @atom:*_b*_aCY*_d*_i*
  }
}
"""


def test_bond_without_parameters_is_explained():
    reason = moltemplate_failure_reason(NO_BOND_STDERR)
    assert reason.startswith(
        "the force field has no bond parameters between atom types "
        "56 (bond class CT) and 962 (bond class CF)")
    assert "polymer_1/monomer[0]/C1 - C2" in reason
    assert "extra_parameters" in reason


def test_bond_between_plain_type_names():
    stderr = NO_BOND_STDERR.replace("OPLSAA/56_bCT_aCT_dCT_iCT", "GAFF2/c3") \
                           .replace("OPLSAA/962_bCF_aCF_dCF_iCF", "GAFF2/xx")
    assert "between atom types c3 and xx" in moltemplate_failure_reason(stderr)


def test_other_moltemplate_errors_are_passed_on():
    stderr = "building templates... done\nError: something else\n   at line 3\n"
    assert moltemplate_failure_reason(stderr) == "Error: something else at line 3"
    assert moltemplate_failure_reason("all done\n") == ""


def test_extra_parameters_file_must_exist(tmp_path):
    from AutoPoly import System
    with pytest.raises(ValidationError, match="extra_parameters file not found"):
        BoxPacker(System(out=str(tmp_path)), "x",
                  extra_parameters=[tmp_path / "missing.lt"])


def _build(tmp_path, name, models, **packer_kwargs):
    from AutoPoly import System
    from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
    from AutoPoly.pipeline.typing import UnitTyper

    system = System(out=str(tmp_path))
    geom = GeometryBuilder(system, name, GeometryConfig(rng_seed=3)).build(models)
    units = UnitTyper(geom.dir, "oplsaa").type()
    BoxPacker(system, name, strategy="grid", rng_seed=3,
              box_dims=(30.0, 30.0, 30.0), **packer_kwargs).pack(units)
    return tmp_path / name


def _ethylcyclopropane():
    from AutoPoly import Molecule
    return [Molecule(Count=1, Smiles="CCC1CC1", Name="ecp")]


@pytest.mark.integration
def test_missing_angle_is_refused(tmp_path):
    with pytest.raises(WorkflowError) as err:
        _build(tmp_path, "ecp", _ethylcyclopropane())
    text = str(err.value)
    assert "No oplsaa parameters for 1 angle (54-57-712 [CT-CT-CY] x1)" in text
    assert "extra_parameters" in text


@pytest.mark.integration
def test_extra_parameters_supply_the_angle(tmp_path, caplog):
    from AutoPoly.pipeline.topology_check import missing_bonded_terms

    extra = tmp_path / "ct_ct_cy.lt"
    extra.write_text(CT_CT_CY_LT)
    with caplog.at_level(logging.WARNING, logger="AutoPoly.core.logger"):
        proj = _build(tmp_path / "out", "ecp", _ethylcyclopropane(),
                      extra_parameters=[extra])

    missing = missing_bonded_terms(proj / "system.data")
    assert not missing["angle"]
    # the CT-CY torsions are still missing: a warning, not an error
    assert missing["dihedral"]
    assert any("dihedrals (" in r.getMessage() and "[HC-CT-CT-CY]" in r.getMessage()
               for r in caplog.records)
    assert re.search(r"angle_coeff\s+\d+\s+61\.23 109\.87",
                     (proj / "system.in.settings").read_text())
    system_lt, = (proj / "moltemplate").rglob("system.lt")
    imports = re.findall(r'^import "(\S+)"', system_lt.read_text(), re.M)
    assert imports[:2] == ["oplsaa.lt", "extra_parameters_1_ct_ct_cy.lt"]


@pytest.mark.integration
def test_bond_without_parameters_stops_with_the_types(tmp_path):
    from AutoPoly import Polymer

    pvdf = Polymer(chain_num=1, sequence=[
        "CC(F)(F)[*]", "[*]CC(F)(F)[*]", "[*]CC(F)F"])
    with pytest.raises(WorkflowError,
                       match=r"no bond parameters between atom types "
                             r"\d+ \(bond class CT\) and 962 \(bond class CF\)"):
        _build(tmp_path, "pvdf", [pvdf])
