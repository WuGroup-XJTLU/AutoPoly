"""Detection of angles/dihedrals that moltemplate left out of system.data."""

from AutoPoly.pipeline.topology_check import format_missing, missing_bonded_terms

# Butane-like chain C1-C2-C3-C4 with one H on C1; the data file lacks the
# C1-C2-C3 angle and the H-C1-C2-C3 dihedral.
DATA = """\
LAMMPS data

     5  atoms
     4  bonds

Masses

1 12.01  # 54_bCT_aCT_dCT_iCT
2 1.008  # hc

Atoms  # full

1 1 1 0.0 0.0 0.0 0.0
2 1 1 0.0 1.5 0.0 0.0
3 1 1 0.0 3.0 0.0 0.0
4 1 1 0.0 4.5 0.0 0.0
5 1 2 0.0 -1.0 0.0 0.0

Bonds

1 1 1 2
2 1 2 3
3 1 3 4
4 1 1 5

Angles

1 1 2 3 4
2 1 5 1 2

Dihedrals

1 1 1 2 3 4
"""


def test_reports_missing_angles_and_dihedrals(tmp_path):
    path = tmp_path / "system.data"
    path.write_text(DATA)
    missing = missing_bonded_terms(path)
    assert missing["angle"] == {("54", "54", "54"): 1}
    assert missing["dihedral"] == {("54", "54", "54", "hc"): 1}
    text = format_missing(missing)
    assert "1 angles (54-54-54 x1)" in text
    assert "1 dihedrals (54-54-54-hc x1)" in text


def test_type_filter_skips_other_atoms(tmp_path):
    path = tmp_path / "system.data"
    path.write_text(DATA)
    missing = missing_bonded_terms(path, type_names={"54"})
    assert missing["angle"] == {("54", "54", "54"): 1}
    assert not missing["dihedral"]  # involves hc, which is filtered out
    assert not any(missing_bonded_terms(path, type_names={"hc"}).values())
