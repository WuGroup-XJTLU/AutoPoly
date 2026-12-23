#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OPLS-AA and L-OPLS parameter subsets written for moltemplate
(ForceFieldManager.make_oplsaa_lt_subset).

The bonded-rule filter is checked against an independent oracle: a
"By Type" rule of oplsaa.lt applies when each of its @atom globs matches
the full name (``54_bCT_aCT_dCT_iCT``) of a used type, which is how
moltemplate matches them.  Every such rule must survive the filter,
except the ones for BOSS class C* (named C£), whose ``C**`` globs match
any carbon although no atom type has that class.
"""

import fnmatch
import json
import re
from pathlib import Path

import pytest

import AutoPoly
from AutoPoly.core.exceptions import WorkflowError
from AutoPoly.forcefields.force_field import ForceFieldManager

EXTERN = Path(AutoPoly.__file__).parent / "extern"
OPLSAA_LT = EXTERN / "moltemplate" / "force_fields" / "oplsaa.lt"
REFERENCE = Path(__file__).parents[1] / "data" / "opls_reference_types.json"

_DEF = re.compile(r"^\s*@(bond|angle|dihedral|improper):(\S+)\s+(@atom:.*)$")
_COEFF = re.compile(r"^\s*(bond|angle|dihedral|improper)_coeff\s+@\1:(\S+)")
_REPLACE = re.compile(r"replace\{\s*@atom:(\S+)\s+@atom:(\S+)\s*\}")

PE_L_TYPES = ["54L", "57L", "60LCH3", "60LCH2"]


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
        and "C£" not in key[1]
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


def test_subset_leaves_out_class_c_star_rules(tmp_path, oplsaa_text):
    """
    PVDF's CT-CF bond and its CF angles have no OPLS-AA parameters; the
    C£ (BOSS class C*, tryptophan) rules used to supply them, as "C**"
    matches any carbon class.  The terms must stay missing (moltemplate
    then reports them) instead.
    """
    types = ["56", "57", "60", "962", "965", "966", "967"]
    full = dict(_REPLACE.findall(oplsaa_text))
    names = [full[t] for t in types]
    star = {key for key, globs in _rules(oplsaa_text).items()
            if "C£" in key[1]
            and all(any(fnmatch.fnmatchcase(n, g) for n in names) for g in globs)}
    assert ("bond", "C£_CT") in star  # what the old filter kept
    text = _subset(tmp_path, "oplsaa", types)
    assert "C£" not in text


def test_oplsaa_subset_rejects_l_types(tmp_path):
    with pytest.raises(WorkflowError, match="force_field='lopls'"):
        _subset(tmp_path, "oplsaa", ["54L", "60LCH3"])


class TestLoplsSubset:
    def test_pe_subset(self, tmp_path):
        text = _subset(tmp_path, "lopls", PE_L_TYPES)
        assert not re.search(r"^\s*import\b", text, re.M)
        rules = _rules(text)
        assert ("dihedral", "CTL_CTL_CTL_CTL") in rules
        assert ("dihedral", "CML_CML_CTL_CTL") not in rules
        assert _coeffs(text) == set(rules)
        # unused L types are left out entirely
        assert not re.search(r"@atom:(142L|144L|465L)\b", text)
        for t in PE_L_TYPES:
            assert re.search(rf"replace\{{\s*@atom:{t}\s+@atom:{t}_b", text)
            assert re.search(rf"pair_coeff\s+@atom:{t}_\S+\s+@atom:{t}_", text)
        assert "set type @atom:54L charge -0.222" in text
        assert "set type @atom:60LCH2 charge 0.074" in text
        # L-OPLS rules follow the OPLS-AA ones (moltemplate: last match wins)
        assert text.index("@dihedral:CTL_CTL_CTL_CTL") > text.index("@dihedral:CT_CT_CT_CT")

    def test_charges_come_from_the_typer_table(self, tmp_path):
        """loplsaa.lt lists the diol O under 227L; the subset uses 169L."""
        text = _subset(tmp_path, "lopls", ["169L", "170L", "57", "60"])
        assert "set type @atom:169L charge -0.7" in text
        assert "set type @atom:170L charge 0.435" in text
        assert not re.search(r"@atom:227L\b", text)

    def test_mixed_opls_and_l_types(self, tmp_path):
        """A L-OPLS system also uses plain OPLS-AA types (aromatic ring)."""
        text = _subset(tmp_path, "lopls", PE_L_TYPES + ["145", "146"])
        assert re.search(r"replace\{\s*@atom:145\s+@atom:145_b", text)
        assert "# Atom types used: 145, 146, 54L, 57L, 60LCH2, 60LCH3" in text
        assert ("angle", "CA_CA_CA") in _rules(text)


@pytest.mark.integration
def test_lopls_pe_end_to_end(tmp_path):
    """L-OPLS PE goes through moltemplate with every bonded term typed."""
    from AutoPoly import System, Polymer
    from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
    from AutoPoly.pipeline.packer import BoxPacker
    from AutoPoly.pipeline.typing import UnitTyper

    system = System(out=str(tmp_path))
    poly = Polymer(chain_num=1, sequence=["CC[*]", "[*]CC[*]", "[*]CC"])
    geom = GeometryBuilder(system, "lopls_pe",
                           GeometryConfig(rng_seed=5)).build([poly])
    units = UnitTyper(geom.dir, "lopls").type()
    BoxPacker(system, "lopls_pe", strategy="grid", rng_seed=5,
              box_dims=(30.0, 30.0, 30.0)).pack(units)

    data = (tmp_path / "lopls_pe" / "system.data").read_text()
    counts = {m[2]: int(m[1]) for m in re.finditer(
        r"^\s*(\d+)\s+(atoms|bonds|angles|dihedrals)\s*$", data, re.M)}
    # hexane C6H14: 20 atoms, 19 bonds, 36 angles, 45 dihedrals
    assert counts == {"atoms": 20, "bonds": 19, "angles": 36, "dihedrals": 45}
    assert "54L_bCT_aCT_dCTL_iCT" in data
    settings = (tmp_path / "lopls_pe" / "system.in.settings").read_text()
    assert "0.6446926386" in settings  # L-OPLS CTL-CTL-CTL-CTL torsion
