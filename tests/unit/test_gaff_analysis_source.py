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


PE_MONOMER_LT = """\
import "{lt_file}"
PEMonomer inherits {cls} {{
  write("Data Atoms") {{
    $atom:c1 $mol @atom:c3  0.0  0.0  0.0  0.0
    $atom:c2 $mol @atom:c3  0.0  1.5  0.0  0.0
    $atom:h1 $mol @atom:hc  0.0  0.0  1.0  0.0
    $atom:h2 $mol @atom:hc  0.0  1.5  1.0  0.0
  }}
  write("Data Bond List") {{
    $bond:b1 $atom:c1 $atom:c2
    $bond:b2 $atom:c1 $atom:h1
    $bond:b3 $atom:c2 $atom:h2
  }}
}}
"""


def _by_type_rules(text, kind):
    """(name, atom types) of every '@<kind>:' rule in a 'By Type' block."""
    rules = []
    for line in text.splitlines():
        if f"@{kind}:" in line and "@atom:" in line and "_coeff" not in line:
            name = re.search(rf"@{kind}:(\S+)", line).group(1)
            rules.append((name, re.findall(r"@atom:(\S+)", line)))
    return rules


@pytest.mark.parametrize("ff", sorted(CASES))
def test_subset_keeps_terms_between_monomers(ff, tmp_path):
    """
    A 2-carbon PE monomer has no c3-c3-c3 angle, but the chain does.

    The subset used to keep only the angles/dihedrals found inside single
    monomer files, so moltemplate silently skipped every backbone C-C-C
    angle of PE. It must keep every rule whose atom types all occur in the
    system (wildcards allowed), and only those, in source order.
    """
    lt_file, cls, _ = CASES[ff]
    monomer = tmp_path / "monomer.lt"
    monomer.write_text(PE_MONOMER_LT.format(lt_file=lt_file, cls=cls))
    GAFFAnalyzer(str(tmp_path), str(EXTERN), ff).create_gaff_subset(
        monomer_files=[str(monomer)])

    subset = (tmp_path / "gaff_subset.lt").read_text()
    source = (FF_DIR / lt_file).read_text()
    used = {"c3", "hc", "*"}
    for kind in ("bond", "angle", "dihedral", "improper"):
        expected = [r for r in _by_type_rules(source, kind)
                    if set(r[1]) <= used]
        assert _by_type_rules(subset, kind) == expected, kind
    assert ("c3-c3-c3", ["c3", "c3", "c3"]) in _by_type_rules(subset, "angle")
    assert re.search(r"angle_coeff @angle:c3-c3-c3 ", subset)


AMIDE_MONOMER_LT = """\
import "gaff2.lt"
AmideMonomer inherits GAFF2 {{
  write("Data Atoms") {{
    $atom:c1 $mol @atom:c3  0.0  0.0  0.0  0.0
    $atom:c2 $mol @atom:c   0.0  1.5  0.0  0.0
    $atom:o1 $mol @atom:o   0.0  2.2  1.0  0.0
    $atom:n1 $mol @atom:ns  0.0  2.2 -1.0  0.0
    $atom:h1 $mol @atom:hn  0.0  3.2 -1.0  0.0
    $atom:h2 $mol @atom:hc  1.0  0.0  0.0  0.0
  }}
  write("Data Bond List") {{
    $bond:b1 $atom:c1 $atom:c2
    $bond:b2 $atom:c2 $atom:o1
    $bond:b3 $atom:c2 $atom:n1
    $bond:b4 $atom:n1 $atom:h1
    $bond:b5 $atom:c1 $atom:h2
  }}
}}
"""


def test_subset_adds_parmchk2_equivalent_type_rules(tmp_path):
    """
    GAFF2's amide N-H type ns has no X-c-ns-X torsion; parmchk2 takes it
    from the equivalent type n (X-c-n-X). The subset adds such copies
    before the original rules, so the file's own ns rules still win.
    """
    monomer = tmp_path / "monomer.lt"
    monomer.write_text(AMIDE_MONOMER_LT.format())
    GAFFAnalyzer(str(tmp_path), str(EXTERN), "gaff2").create_gaff_subset(
        monomer_files=[str(monomer)])
    subset = (tmp_path / "gaff_subset.lt").read_text()
    source = (FF_DIR / "gaff2.lt").read_text()

    rules = _by_type_rules(subset, "dihedral")
    names = [name for name, _ in rules]
    copy = "X-c-ns-X_eq_X-c-n-X"
    assert (copy, ["*", "c", "ns", "*"]) in rules
    coeff = re.search(rf"dihedral_coeff @dihedral:{re.escape(copy)} (.*?)\s+#", subset)
    source_coeff = re.search(r"dihedral_coeff @dihedral:X-c-n-X (.*?)\s+#", source)
    assert coeff.group(1) == source_coeff.group(1)
    # copies come before every rule of the file itself
    first_original = min(i for i, n in enumerate(names) if "_eq_" not in n)
    assert all("_eq_" in n for n in names[:first_original])
    assert all("_eq_" not in n for n in names[first_original:])
    # the file's own ns rules are kept (and, coming later, take precedence)
    own = [r for r in _by_type_rules(source, "dihedral")
           if "ns" in r[1] and set(r[1]) <= {"c3", "c", "o", "ns", "hn", "hc", "*"}]
    assert own and all(r in rules for r in own)
    assert ("X-X-ns-hn_eq_X-X-n-hn", ["*", "*", "ns", "hn"]) in \
        _by_type_rules(subset, "improper")


# ---------------------------------------------------------------------------
# parmchk2-style parameters from corresponding atom types
# ---------------------------------------------------------------------------
#: missing term -> source rule, checked against AmberTools 26 parmchk2
#: (frcmod "same as ..." comments) where they agree; for the GAFF2 ring
#: torsions of furan/thiophene the cc<->cd swapped ring torsion is used
#: instead of parmchk2's vinyl-ether cd-cc-os-c2 / generic X-c2-ss-X.
CORRESPONDING = {
    "gaff": {
        ("cx", "cx", "c3", "hc"): "hc-c3-c3-c3",   # methylcyclopropane
        ("hc", "c3", "cx", "hc"): "hc-c3-c3-hc",
        ("cy", "cy", "c3", "hc"): "hc-c3-c3-c3",   # methylcyclobutane
        ("cc", "cd", "os", "cd"): "X-c2-os-X",     # furan
        ("cd", "ss", "cd", "h4"): "X-c2-ss-X",     # thiophene
        ("ca", "ca", "ce", "ha"): "X-c2-ca-X",     # styrene
        ("c2", "ce", "cg", "n1"): "X-c1-ce-X",     # acrylonitrile
    },
    "gaff2": {
        ("cx", "cx", "c3", "hc"): "c3-c3-c3-hc",
        ("hc", "c3", "cx", "hc"): "hc-c3-c3-hc",
        ("cd", "os", "cd", "h4"): "X-c2-os-X",
        ("cc", "cd", "os", "cd"): "cd-cc-os-cc",
        ("cc", "cd", "ss", "cd"): "cd-cc-ss-cc",
        ("ca", "ca", "ce", "ha"): "X-c2-ca-X",
    },
}


@pytest.mark.parametrize("ff", sorted(CORRESPONDING))
def test_corresponding_type_rules_pick_parmchk2_like_sources(ff, tmp_path):
    expected = CORRESPONDING[ff]
    missing = {"angle": {}, "dihedral": {t: 1 for t in expected}}
    missing["dihedral"][("zz", "zz", "zz", "zz")] = 1  # nothing corresponds
    text, filled = GAFFAnalyzer(str(tmp_path), str(EXTERN), ff
                                ).corresponding_type_rules(missing)
    got = {types: source for kind, types, source in filled}
    assert got == expected
    cls = CASES[ff][1]
    assert text.startswith("#") and f"\n{cls} {{\n" in text
    source_lt = (FF_DIR / CASES[ff][0]).read_text()
    for types, source in expected.items():
        name = f"{'-'.join(types)}_corr_{source}"
        atoms = " ".join(f"@atom:{t}" for t in types)
        assert f"@dihedral:{name} {atoms}" in text
        # the source's coefficients, under the new name
        coeff = re.search(rf"dihedral_coeff @dihedral:{re.escape(source)} (.*)",
                          source_lt)[1].strip()
        assert f"dihedral_coeff @dihedral:{name} {coeff}" in text


def test_corresponding_type_rules_fill_angles(tmp_path):
    """Angles go through the same ranking (central atom first)."""
    missing = {"angle": {("ce", "cf", "ce"): 1}, "dihedral": {}}
    _, filled = GAFFAnalyzer(str(tmp_path), str(EXTERN), "gaff"
                             ).corresponding_type_rules(missing)
    assert filled == [("angle", ("ce", "cf", "ce"), "cd-cf-ce")]


def test_corresponding_type_rules_nothing_missing(tmp_path):
    text, filled = GAFFAnalyzer(str(tmp_path), str(EXTERN), "gaff2"
                                ).corresponding_type_rules({"angle": {}, "dihedral": {}})
    assert (text, filled) == ("", [])


@pytest.mark.integration
@pytest.mark.parametrize("ff", sorted(CASES))
def test_missing_terms_filled_end_to_end(ff, tmp_path, caplog):
    """Methylcyclopropane: the cx-c3 torsions gaff(2).dat lacks are added."""
    import logging
    from AutoPoly import System, Molecule
    from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
    from AutoPoly.pipeline.packer import BoxPacker
    from AutoPoly.pipeline.topology_check import missing_bonded_terms
    from AutoPoly.pipeline.typing import UnitTyper

    system = System(out=str(tmp_path))
    mol = Molecule(Count=2, Smiles="CC1CC1", Name="mcp")
    geom = GeometryBuilder(system, "mcp", GeometryConfig(rng_seed=3)).build([mol])
    units = UnitTyper(geom.dir, ff).type()
    with caplog.at_level(logging.WARNING, logger="AutoPoly.core.logger"):
        BoxPacker(system, "mcp", strategy="grid", rng_seed=3,
                  box_dims=(25.0, 25.0, 25.0)).pack(units)
    proj = tmp_path / "mcp"
    assert missing_bonded_terms(proj / "system.data") == {
        "angle": {}, "dihedral": {}}
    # (moltemplate's .lt inputs end up in moltemplate/input/)
    corr_lt, = (proj / "moltemplate").rglob(f"{CASES[ff][0][:-3]}_corresponding.lt")
    assert "cx-cx-c3-hc_corr_" in corr_lt.read_text()
    system_lt, = (proj / "moltemplate").rglob("system.lt")
    assert f'import "{corr_lt.name}"' in system_lt.read_text()
    assert any("as parmchk2 does" in r.getMessage() for r in caplog.records)
    assert not any("moltemplate left these terms out" in r.getMessage()
                   for r in caplog.records)
