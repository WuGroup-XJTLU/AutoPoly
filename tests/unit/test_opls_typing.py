"""
OPLS-AA atom typing (AutoPoly/extern/rdlt_data/opls_lt_2024.fdefn).

* The committed table is the output of tools/generate_opls_fdefn.py.
* Every emitted type exists in oplsaa.lt, on an atom of the same element, and
  the charge dictionary agrees with the "In Charges" section of oplsaa.lt.
* The table reproduces tests/data/opls_reference_types.json (regenerate with
  tools/make_opls_reference.py, which also compares with foyer).
* OPLS-AA charges are group-neutral, so a molecule typed without ANALOG rules
  must carry exactly its formal charge; a wrong type usually breaks this.
* Chemistry the table does not cover raises AtomTypingError.
* L-OPLS (lopls_lt.fdefn) is the same table with L-OPLS types for alkane
  and alkene segments, alcohols and esters; it keeps molecules neutral.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest
from rdkit import Chem

from AutoPoly.monomers.monomer_generator import AtomTypingError, SMARTSTyper

REPO = Path(__file__).resolve().parent.parent.parent
FF_DIR = REPO / "AutoPoly" / "extern" / "moltemplate" / "force_fields"
LT = FF_DIR / "oplsaa.lt"
LOPLS_LT = FF_DIR / "loplsaa.lt"
FDEFN = REPO / "AutoPoly" / "extern" / "rdlt_data" / "opls_lt_2024.fdefn"
LOPLS_FDEFN = REPO / "AutoPoly" / "extern" / "rdlt_data" / "lopls_lt.fdefn"
REFERENCE = json.loads((REPO / "tests" / "data" / "opls_reference_types.json").read_text())
MOLECULES = REFERENCE["molecules"]
BY_NAME = {m["name"]: m for m in MOLECULES}


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lt_charges():
    """{type: (element, charge)} from the "In Charges" section of oplsaa.lt."""
    pattern = re.compile(r"set type @atom:(\S+)\s+charge\s+(\S+)\s+#\s*(\w+)")
    return {m[1]: (m[3], float(m[2])) for m in pattern.finditer(LT.read_text())}


@pytest.fixture(scope="module")
def typer():
    return SMARTSTyper("oplsaa", verbose=False)


def _types(typer, smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    typer.assign_atom_types(mol)
    return mol, [a.GetProp("AtomType")[len("@atom:"):] for a in mol.GetAtoms()]


def test_committed_tables_match_generator():
    gen = _load_tool("generate_opls_fdefn")
    assert FDEFN.read_text() == gen.render(gen.opls_rules())
    assert LOPLS_FDEFN.read_text() == gen.render(gen.lopls_rules(), gen.LOPLS_HEADER)


def test_table_types_exist_in_oplsaa_lt():
    lt = _lt_charges()
    emitted = set(re.findall(r"DefineFeature @atom:(\S+)", FDEFN.read_text()))
    assert emitted and not emitted - set(lt)


def test_charge_dict_matches_oplsaa_lt(typer):
    lt = _lt_charges()
    wrong = {t: (typer.charge_dict.get("@atom:" + t), q)
             for t, (_, q) in lt.items()
             if abs(typer.charge_dict.get("@atom:" + t, float("nan")) - q) > 1e-9}
    assert not wrong


def test_table_matches_reference(typer):
    wrong = []
    for entry in MOLECULES:
        _, types = _types(typer, entry["smiles"])
        if " ".join(types) != entry["types"]:
            wrong.append(f"{entry['name']}: expected {entry['types']!r}, got {' '.join(types)!r}")
    assert not wrong, "\n".join(wrong)


def test_typed_atoms_have_the_element_of_their_type(typer):
    lt = _lt_charges()
    wrong = []
    for entry in MOLECULES:
        mol, types = _types(typer, entry["smiles"])
        for atom, t in zip(mol.GetAtoms(), types):
            if lt[t][0] != atom.GetSymbol():
                wrong.append(f"{entry['name']}: {atom.GetSymbol()}{atom.GetIdx()} -> {t} ({lt[t][0]})")
    assert not wrong, "\n".join(wrong)


def test_molecules_without_analog_rules_carry_their_formal_charge():
    wrong = [f"{m['name']}: net {m['net_charge']:+.4f}, formal {m['formal_charge']:+d}"
             for m in MOLECULES
             if not m["analog"] and abs(m["net_charge"] - m["formal_charge"]) > 1e-6]
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("name, types", [
    # OPLS/2020 alkane and alkylbenzene types (oplsaa.lt 54-64)
    ("pp_trimer", "55 58 55 57 58 55 57 58 55"),
    ("cumene", "55 63 55 145"),
    # ester acyl alpha H is ketone H (282), alkoxy H is 469
    ("methyl_acetate", "54 465 466 467 468 282 282 282 469 469 469"),
    # carboxylic acid: 267/268/269/270, acyl CH3 is an alkane C (135 -> 54)
    ("acetic_acid", "54 267 269 268 60 60 60 270"),
    # nitrile alpha C/H (oplsaa.lt 755/759), DMSO C/S/O (498/496/497)
    ("acetonitrile", "755 754 753 759 759 759"),
    ("dmso", "498 496 498 497 60 60 60 60 60 60"),
    ("water", "9999 9998 9998"),
])
def test_selected_types(typer, name, types):
    entry = BY_NAME[name]
    _, got = _types(typer, entry["smiles"])
    assert " ".join(got[:len(types.split())]) == types


def test_pvc_methine_is_secondary_chloride(typer):
    _, types = _types(typer, "CC(Cl)CC(Cl)C")
    assert types[1] == types[4] == "973"


@pytest.mark.parametrize("name", sorted(REFERENCE["untypable"]))
def test_untypable_molecules_raise(typer, name):
    mol = Chem.AddHs(Chem.MolFromSmiles(REFERENCE["untypable"][name]["smiles"]))
    with pytest.raises(AtomTypingError, match="match no oplsaa atom-type rule"):
        typer.assign_atom_types(mol)


def test_reference_covers_the_audited_gaps():
    """Chemistry that used to be untyped or mistyped is in the reference."""
    for name in ["water", "ammonia", "trimethylamine", "pyridine", "imidazole",
                 "nitromethane", "dimethyl_sulfone", "pvc_dimer", "pdms_frag",
                 "trimethylsilanol", "iodomethane", "acetonitrile", "dmso",
                 "acetic_acid", "methyl_acetate", "phenyl_acetate", "ethanol"]:
        assert name in BY_NAME, name


# ---------------------------------------------------------------------------
# L-OPLS
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lopls():
    return SMARTSTyper("lopls", verbose=False)


def test_lopls_types_exist_with_their_charges(lopls):
    gen = _load_tool("generate_opls_fdefn")
    defined = set(re.findall(r"replace\{\s*@atom:(\S+)", LOPLS_LT.read_text()))
    emitted = set(re.findall(r"DefineFeature @atom:(\S+)", LOPLS_FDEFN.read_text()))
    l_types = {t for t in emitted if not t.isdigit()}
    assert l_types == set(gen.L_OPLS_CHARGES) and l_types <= defined
    assert {t for t in emitted if t.isdigit()} <= set(_lt_charges())
    for t, q in gen.L_OPLS_CHARGES.items():
        assert lopls.charge_dict["@atom:" + t] == q


@pytest.mark.parametrize("smiles, types", [
    ("CCCC", "54L 57L 57L 54L" + " 60LCH3" * 3 + " 60LCH2" * 4 + " 60LCH3" * 3),
    # cis-2-butene: isolated alkene, L-OPLS =CH- and its H; the allylic
    # CH3 is not an alkane-segment carbon
    ("C/C=C\\C", "54 142L 142L 54 60 60 60 144L 144L 60 60 60"),
    ("CCCCO", "54L 57L 57 157 154L" + " 60LCH3" * 3 + " 60LCH2" * 2 + " 60" * 4 + " 155L"),
    ("CC(=O)OC", "54 465L 466L 467L 468 282 282 282 469 469 469"),
    # rings and carbons next to functional groups keep OPLS-AA types
    ("C1CCCCC1", " ".join(["57"] * 6 + ["60"] * 12)),
])
def test_lopls_types(lopls, smiles, types):
    _, got = _types(lopls, smiles)
    assert " ".join(got) == types


def test_lopls_keeps_reference_molecules_neutral(lopls):
    wrong = []
    for entry in MOLECULES:
        if entry["analog"]:
            continue
        mol, types = _types(lopls, entry["smiles"])
        q = sum(lopls.charge_dict["@atom:" + t] for t in types)
        if abs(q - entry["formal_charge"]) > 1e-6:
            wrong.append(f"{entry['name']}: {q:+.4f}")
    assert not wrong, "\n".join(wrong)
