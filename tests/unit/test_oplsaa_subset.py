#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OPLS-AA parameter subsets written for moltemplate
(ForceFieldManager.make_oplsaa_lt_subset).

The bonded-rule filter is checked against an independent oracle: a
"By Type" rule of oplsaa.lt applies when each of its @atom globs matches
the full name (``54_bCT_aCT_dCT_iCT``) of a used type, which is how
moltemplate matches them.  Every such rule must survive the filter.
"""

import fnmatch
import json
import re
from pathlib import Path

import pytest

import AutoPoly
from AutoPoly.forcefields.force_field import ForceFieldManager

EXTERN = Path(AutoPoly.__file__).parent / "extern"
OPLSAA_LT = EXTERN / "moltemplate" / "force_fields" / "oplsaa.lt"
REFERENCE = Path(__file__).parents[1] / "data" / "opls_reference_types.json"

_DEF = re.compile(r"^\s*@(bond|angle|dihedral|improper):(\S+)\s+(@atom:.*)$")
_COEFF = re.compile(r"^\s*(bond|angle|dihedral|improper)_coeff\s+@\1:(\S+)")
_REPLACE = re.compile(r"replace\{\s*@atom:(\S+)\s+@atom:(\S+)\s*\}")



def _subset(tmp_path, ff, types):
    """Write a monomer .lt using ``types`` and return the subset text."""
    lt = tmp_path / "monomer.lt"
    atoms = [f"    $atom:a{i} $mol:. @atom:{t} 0.0 0.0 0.0 0.0"
             for i, t in enumerate(types)]
    lt.write_text("M {\n  write(\"Data Atoms\") {\n" + "\n".join(atoms)
                  + "\n  }\n}\n")
    ForceFieldManager(str(tmp_path), str(EXTERN), "", ff,
                      monomer_files=[str(lt)]).make_oplsaa_lt_subset()
    name = "loplsaa.lt" if ff == "lopls" else "oplsaa.lt"
    return (tmp_path / name).read_text()


def _rules(text):
    """{(kind, name): [atom globs]} of the "By Type" rules in ``text``."""
    out = {}
    for line in text.splitlines():
        m = _DEF.match(line)
        if m:
            out[(m[1], m[2])] = re.findall(r"@atom:(\S+)", m[3])
    return out


def _coeffs(text):
    return {(m[1], m[2]) for line in text.splitlines() if (m := _COEFF.match(line))}


@pytest.fixture(scope="module")
def oplsaa_text():
    return OPLSAA_LT.read_text()


@pytest.fixture(scope="module")
def reference():
    data = json.loads(REFERENCE.read_text())
    return {m["name"]: m["types"].split() for m in data["molecules"]}


@pytest.mark.parametrize("name", [
    "thf", "diethyl_ether", "peo_dimer", "pmma_dimer", "ps_dimer",
    "dmso", "nylon6_frag", "pet_frag", "pan_dimer",
])
def test_subset_keeps_every_applicable_rule(tmp_path, oplsaa_text, reference, name):
    types = sorted(set(reference[name]))
    full = dict(_REPLACE.findall(oplsaa_text))
    names = [full[t] for t in types]
    expected = {
        key for key, globs in _rules(oplsaa_text).items()
        if all(any(fnmatch.fnmatchcase(n, g) for n in names) for g in globs)
    }
    text = _subset(tmp_path, "oplsaa", types)
    kept = set(_rules(text))
    assert expected - kept == set()
    # every kept rule has its coefficients, and no coefficient is orphaned
    assert _coeffs(text) == kept


def test_subset_keeps_partial_wildcard_ether_torsion(tmp_path, reference):
    """HC-CT-OS-C? (``C?*`` glob) used to be dropped from every ether."""
    text = _subset(tmp_path, "oplsaa", sorted(set(reference["thf"])))
    assert "@dihedral:HC_CT_OS_C€ " in text
    assert "dihedral_coeff @dihedral:HC_CT_OS_C€ " in text
