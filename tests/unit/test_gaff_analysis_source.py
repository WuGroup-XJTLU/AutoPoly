"""Regression tests for GAFF/GAFF2 parameter-source selection.

GAFF must filter and fall back to the bundled ``gaff.lt``; GAFF2 must use the
bundled ``gaff2.lt`` (regenerated from the AMBER GAFF2 2.2.30 ``.dat``).
These tests exercise the real subset/fallback code paths with the packaged
parameter files, so they do not depend on any machine-local data path.
"""
import re
from pathlib import Path

import pytest

from AutoPoly.forcefields.gaff_analysis import GAFFAnalyzer
from AutoPoly.core.conf import FORCE_FIELD_REGISTRY

EXTERN = Path(__file__).resolve().parents[2] / "AutoPoly" / "extern"
FF_DIR = EXTERN / "moltemplate" / "force_fields"

#: (force field, lt file, moltemplate class, c3-c3 pair epsilon)
CASES = {
    "gaff": ("gaff.lt", "GAFF", 0.1094),
    "gaff2": ("gaff2.lt", "GAFF2", 0.1078),
}

MONOMER_LT = """\
import "{lt_file}"
TestMonomer inherits {cls} {{
  write("Data Atoms") {{
    $atom:a1 $mol @atom:c3  0.0  0.0  0.0  0.0
    $atom:a2 $mol @atom:oh -0.5  1.4  0.0  0.0
    $atom:a3 $mol @atom:hc  0.1  0.0  1.0  0.0
    $atom:a4 $mol @atom:ho  0.1  2.1  0.0  0.0
  }}
  write("Data Bond List") {{
    $bond:b1 $atom:a1 $atom:a2
    $bond:b2 $atom:a1 $atom:a3
    $bond:b3 $atom:a2 $atom:a4
  }}
}}
"""


@pytest.mark.parametrize("ff", sorted(CASES))
def test_registry_selects_matching_lt_file(ff):
    lt_file, cls, _ = CASES[ff]
    entry = FORCE_FIELD_REGISTRY[ff]
    assert entry["lt_file"] == lt_file
    assert entry["inherits"] == cls
    assert (FF_DIR / entry["lt_file"]).is_file()


@pytest.mark.parametrize("ff", sorted(CASES))
def test_fallback_uses_matching_source_and_class(ff, tmp_path):
    """No monomers -> full file copied under the registry name/class."""
    lt_file, cls, _ = CASES[ff]
    analyzer = GAFFAnalyzer(str(tmp_path), str(EXTERN), ff)
    analyzer.create_gaff_subset(monomer_files=[])

    dst = tmp_path / lt_file
    assert dst.is_file() and not dst.is_symlink()
    text = dst.read_text()
    assert re.search(rf"^{cls} \{{", text, re.MULTILINE)
    # The other force field's file must not be the source.
    other = "gaff2" if ff == "gaff" else "gaff"
    assert f"amber2lt.py --in {other}.dat" not in text
    assert f"amber2lt.py --in {ff}.dat" in text


@pytest.mark.parametrize("ff", sorted(CASES))
def test_subset_uses_matching_source_parameters(ff, tmp_path):
    """The filtered subset must carry the source file's own parameter values."""
    lt_file, cls, c3_eps = CASES[ff]
    monomer = tmp_path / "monomer.lt"
    monomer.write_text(MONOMER_LT.format(lt_file=lt_file, cls=cls))

    analyzer = GAFFAnalyzer(str(tmp_path), str(EXTERN), ff)
    analyzer.create_gaff_subset(monomer_files=[str(monomer)])

    subset = tmp_path / "gaff_subset.lt"
    assert subset.is_file()
    text = subset.read_text()
    assert f"# {cls} Force Field Subset" in text
    assert re.search(rf"^{cls} \{{", text, re.MULTILINE)

    match = re.search(
        r"pair_coeff @atom:c3 @atom:c3 \S+ (\S+) \S+", text)
    assert match, "c3-c3 pair coefficient missing from the subset"
    assert float(match.group(1)) == pytest.approx(c3_eps, rel=1e-6)

    # gaff.lt and gaff2.lt differ for c3-oh; the subset must match its source.
    bond = re.search(
        r"bond_coeff @bond:c3-oh harmonic (\S+) \S+", text)
    assert bond, "c3-oh bond coefficient missing from the subset"
    source_bond = re.search(
        r"bond_coeff @bond:c3-oh harmonic (\S+) \S+",
        (FF_DIR / lt_file).read_text())
    assert float(bond.group(1)) == pytest.approx(float(source_bond.group(1)))

    link = tmp_path / lt_file
    assert link.is_symlink()
    assert link.resolve() == subset.resolve()
