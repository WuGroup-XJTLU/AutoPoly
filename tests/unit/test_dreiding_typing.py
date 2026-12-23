"""
DREIDING atom typing (AutoPoly/extern/rdlt_data/dreiding_lt.fdefn).

* The committed table and charge dictionary are the output of
  tools/generate_dreiding_fdefn.py.
* Every type the typer can emit (table types and their _b1/_b2 variants)
  exists in dreiding.lt with the mass of its element; no united-atom types.
* Reference molecules get the expected explicit-H types, and the _b1/_b2
  labels reproduce every bond order between conjugated atoms.
* Chemistry dreiding.lt has no type for raises AtomTypingError.
* The DREIDING subset writer keeps wildcard terms (angles *_2*, H-bonds
  *_hd/*_ha) and never names an unused explicit type.
"""

import importlib.util
import pickle
from pathlib import Path

import pytest
from rdkit import Chem

from AutoPoly.monomers.monomer_generator import (
    AtomTypingError,
    SMARTSTyper,
    _DREIDING_MULTIPLE_PAIRS,
)

REPO = Path(__file__).resolve().parent.parent.parent
LT = REPO / "AutoPoly" / "extern" / "moltemplate" / "force_fields" / "dreiding.lt"
FDEFN = REPO / "AutoPoly" / "extern" / "rdlt_data" / "dreiding_lt.fdefn"
PKL = REPO / "AutoPoly" / "extern" / "rdlt_data" / "dreiding_lt_dict.pkl"


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load_tool("generate_dreiding_fdefn")
MASSES = GEN.lt_masses(LT)


@pytest.fixture(scope="module")
def typer():
    return SMARTSTyper("dreiding", verbose=False)


def _typed(typer, smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    typer.assign_atom_types(mol)
    return mol


def _types(mol):
    return [a.GetProp("AtomType")[len("@atom:"):] for a in mol.GetAtoms()]


def _element(type_name):
    return type_name.split("_")[0]


# ---------------------------------------------------------------------------
# Table and dictionary
# ---------------------------------------------------------------------------

def test_committed_table_matches_generator():
    assert FDEFN.read_text() == GEN.render(GEN.dreiding_rules())


def test_committed_charge_dict_matches_generator():
    with open(PKL, "rb") as f:
        committed = pickle.load(f)
    assert committed == GEN.charge_dict(GEN.dreiding_rules(), MASSES)
    assert set(committed.values()) == {0.0}


def test_emitted_types_exist_in_dreiding_lt_with_their_element():
    pt = Chem.GetPeriodicTable()
    emitted = GEN.emitted_types(GEN.dreiding_rules(), MASSES)
    for name in emitted:
        assert name in MASSES, name
        element = _element(name)
        assert MASSES[name] == pytest.approx(pt.GetAtomicWeight(element), abs=0.01), name


def test_no_united_atom_types():
    """C_34/C_33/C_32/C_31/C_R1 carry implicit-H masses and LJ."""
    for t, *_ in GEN.dreiding_rules():
        assert t not in ("C_34", "C_33", "C_32", "C_31", "C_R1", "C_R1_b1"), t
    for name in GEN.emitted_types(GEN.dreiding_rules(), MASSES):
        if _element(name) == "C":
            assert MASSES[name] == pytest.approx(12.011), name


# ---------------------------------------------------------------------------
# Reference molecules: heavy-atom types in SMILES order, H types as a set
# ---------------------------------------------------------------------------

EXPECTED = {
    # alkanes, aromatics
    "ethane": ("CC", ["C_3", "C_3"], {"H"}),
    "benzene": ("c1ccccc1", ["C_R"] * 6, {"H"}),
    "biphenyl": ("c1ccc(cc1)-c1ccccc1",
                 ["C_R", "C_R", "C_R", "C_R_b1", "C_R", "C_R",
                  "C_R_b1", "C_R", "C_R", "C_R", "C_R", "C_R"], {"H"}),
    "propyne": ("CC#C", ["C_3", "C_1", "C_1"], {"H"}),
    # alcohols, ethers, water, siloxanes
    "ethanol": ("CCO", ["C_3", "C_3", "O_3_hd"], {"H", "H_HB"}),
    "water": ("O", ["O_3_hd"], {"H_HB"}),
    "dimethyl_ether": ("COC", ["C_3", "O_3_ha", "C_3"], {"H"}),
    "furan": ("c1ccoc1", ["C_R", "C_R", "C_R", "O_R_ha", "C_R"], {"H"}),
    "hmdso": ("C[Si](C)(C)O[Si](C)(C)C",
              ["C_3", "Si_3", "C_3", "C_3", "O_3_ha", "Si_3", "C_3", "C_3", "C_3"], {"H"}),
    # carbonyls: esters, acids, ketones
    "methyl_acetate": ("CC(=O)OC", ["C_3", "C_2", "O_2_ha", "O_3_ha", "C_3"], {"H"}),
    "acetic_acid": ("CC(=O)O", ["C_3", "C_2", "O_2_ha", "O_3_hd"], {"H", "H_HB"}),
    "acetone": ("CC(C)=O", ["C_3", "C_2", "C_3", "O_2_ha"], {"H"}),
    # amides (resonance N), urea, lactam
    "n_methylacetamide": ("CNC(C)=O", ["C_3", "N_R_d2_hd", "C_2", "C_3", "O_2_ha"],
                          {"H", "H_HB"}),
    "dmf": ("CN(C)C=O", ["C_3", "N_R_d2", "C_3", "C_2", "O_2_ha"], {"H"}),
    "nmp": ("CN1CCCC1=O", ["C_3", "N_R_d2", "C_3", "C_3", "C_3", "C_2", "O_2_ha"], {"H"}),
    "urea": ("NC(N)=O", ["N_R_d2_hd", "C_2", "N_R_d2_hd", "O_2_ha"], {"H_HB"}),
    "acetanilide": ("CC(=O)Nc1ccccc1",
                    ["C_3", "C_2", "O_2_ha", "N_R_b1_d2_hd", "C_R_b1",
                     "C_R", "C_R", "C_R", "C_R", "C_R"], {"H", "H_HB"}),
    # amines, aromatic N, imines
    "methylamine": ("CN", ["C_3", "N_3_hd"], {"H", "H_HB"}),
    "trimethylamine": ("CN(C)C", ["C_3", "N_3_ha", "C_3", "C_3"], {"H"}),
    "pyridine": ("c1ccncc1", ["C_R", "C_R", "C_R", "N_R_d1_ha", "C_R", "C_R"], {"H"}),
    "pyrrole": ("c1cc[nH]c1", ["C_R", "C_R", "C_R", "N_R_d2_hd", "C_R"], {"H", "H_HB"}),
    "imine": ("CC=NC", ["C_3", "C_2", "N_2_d1_ha", "C_3"], {"H"}),
    # nitriles, nitro
    "acetonitrile": ("CC#N", ["C_3", "C_1", "N_1_ha"], {"H"}),
    "nitromethane": ("C[N+](=O)[O-]", ["C_3", "N_2_d2", "O_2_ha", "O_2_ha"], {"H"}),
    "nitrobenzene": ("c1ccccc1[N+](=O)[O-]",
                     ["C_R"] * 6 + ["N_2_d2", "O_2_ha", "O_2_ha"], {"H"}),
    # halides
    "chloroform": ("ClC(Cl)Cl", ["Cl", "C_3", "Cl", "Cl"], {"H"}),
    "fluoromethane": ("CF", ["C_3", "F"], {"H"}),
    "bromomethane": ("CBr", ["C_3", "Br"], {"H"}),
    "iodomethane": ("CI", ["C_3", "I"], {"H"}),
    # sulfur (S_3 is DREIDING's only S type)
    "methanethiol": ("CS", ["C_3", "S_3"], {"H"}),
    "thiophene": ("c1ccsc1", ["C_R", "C_R", "C_R", "S_3", "C_R"], {"H"}),
    "dmso": ("CS(C)=O", ["C_3", "S_3", "C_3", "O_2_ha"], {"H"}),
    "dimethyl_sulfone": ("CS(C)(=O)=O", ["C_3", "S_3", "C_3", "O_2_ha", "O_2_ha"], {"H"}),
    # silicon
    "tetramethylsilane": ("C[Si](C)(C)C", ["C_3", "Si_3", "C_3", "C_3", "C_3"], {"H"}),
    # conjugated sp2/sp chains (_b1/_b2 bond-order variants)
    "butadiene": ("C=CC=C", ["C_2", "C_2", "C_2_b2", "C_2_b2"], {"H"}),
    "acrolein": ("C=CC=O", ["C_2", "C_2", "C_2_b2", "O_2_b2_ha"], {"H"}),
    "methyl_methacrylate": ("C=C(C)C(=O)OC",
                            ["C_2", "C_2", "C_3", "C_2_b2", "O_2_b2_ha", "O_3_ha", "C_3"],
                            {"H"}),
    "acrylonitrile": ("C=CC#N", ["C_2", "C_2_b1", "C_1_b1", "N_1_ha"], {"H"}),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_expected_types(typer, name):
    smiles, heavy, h_types = EXPECTED[name]
    mol = _typed(typer, smiles)
    types = _types(mol)
    assert [t for a, t in zip(mol.GetAtoms(), types) if a.GetAtomicNum() > 1] == heavy
    assert {t for a, t in zip(mol.GetAtoms(), types) if a.GetAtomicNum() == 1} == h_types


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_typed_atoms_have_the_element_of_their_type(typer, name):
    mol = _typed(typer, EXPECTED[name][0])
    for atom, t in zip(mol.GetAtoms(), _types(mol)):
        assert t in MASSES, t
        assert _element(t) == atom.GetSymbol(), (atom.GetIdx(), t)


CONJUGATED = ["C=CC=C", "C=CC=CC=C", "C=CC=O", "C=C(C)C(=O)OC", "C=CC#N",
              "O=C1C=CC(=O)C=C1", "OC(=O)C(=O)O", "C#CC#C", "C=C[N+](=O)[O-]",
              "N#CC#N", "CC=CC=NC"]


@pytest.mark.parametrize("smiles", CONJUGATED)
def test_bond_order_labels_reproduce_kekule_bond_orders(typer, smiles):
    """
    dreiding.lt reads a bond between two sp2/sp atoms as a multiple bond
    for the label pairs plain-plain, plain-_b1 and _b2-_b2 only.
    """
    mol = _typed(typer, smiles)
    types = _types(mol)

    def label(t):
        parts = t.split("_")
        return parts[2] if len(parts) > 2 and parts[2] in ("b1", "b2") else ""

    checked = 0
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if types[i].split("_")[1:2] in (["2"], ["1"]) and \
           types[j].split("_")[1:2] in (["2"], ["1"]):
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            multiple = (bond.GetBondTypeAsDouble() >= 2
                        or {a.GetFormalCharge(), b.GetFormalCharge()} == {1, -1})
            pair = {label(types[i]), label(types[j])}
            assert (pair in _DREIDING_MULTIPLE_PAIRS) == multiple, (smiles, i, j, types)
            checked += 1
    assert checked


def test_n_aryl_amide_and_biphenyl_links_are_single_bonds(typer):
    """C_R_b1/N_R_b1 pairs give a single bond; ring bonds stay aromatic."""
    for smiles in ("c1ccc(cc1)-c1ccccc1", "CC(=O)Nc1ccccc1"):
        mol = _typed(typer, smiles)
        types = _types(mol)
        for bond in mol.GetBonds():
            ti, tj = types[bond.GetBeginAtomIdx()], types[bond.GetEndAtomIdx()]
            if ti.startswith(("C_R", "N_R")) and tj.startswith(("C_R", "N_R")):
                both_b1 = "_b1" in ti and "_b1" in tj
                assert both_b1 == (not bond.GetIsAromatic()), (smiles, ti, tj)


# ---------------------------------------------------------------------------
# Untypable chemistry
# ---------------------------------------------------------------------------

UNTYPABLE = {
    "2-pyridone (aromatic C=O)": "O=c1cccc[nH]1",
    "acetate anion": "CC(=O)[O-]",
    "ammonium": "C[NH3+]",
    "trimethylphosphine": "CP(C)C",
    "thioacetone": "CC(C)=S",
    "chloride ion": "[Cl-]",
    "borane": "CB(C)C",
    "sodium": "[Na+]",
}


@pytest.mark.parametrize("name", sorted(UNTYPABLE))
def test_untypable_molecules_raise(typer, name):
    with pytest.raises(AtomTypingError):
        _typed(typer, UNTYPABLE[name])


# ---------------------------------------------------------------------------
# Subset writer
# ---------------------------------------------------------------------------

def _subset(tmp_path, used_types):
    """Write a DREIDING subset for one fake monomer using ``used_types``."""
    from AutoPoly.forcefields.force_field import ForceFieldManager

    monomer = tmp_path / "monomer.lt"
    atoms = "\n".join(
        f"    $atom:a{k} $mol:. @atom:{t} 0.0 0.0 0.0 {float(k)}"
        for k, t in enumerate(sorted(used_types))
    )
    monomer.write_text(
        'import "dreiding.lt"\nM inherits DREIDING {\n'
        '  write("Data Atoms") {\n' + atoms + "\n  }\n}\n"
    )
    ffm = ForceFieldManager.__new__(ForceFieldManager)
    ffm.path_oplsaaprm = str(LT)
    ffm.path_cwd = str(tmp_path)
    ffm._get_monomer_files = lambda: [str(monomer)]
    ffm.make_dreiding_subset()
    return (tmp_path / "dreiding.lt").read_text()


def _explicit_atom_types(text):
    """Wildcard-free @atom: names in the subset (moltemplate defines these)."""
    names = set()
    for part in text.split("@atom:")[1:]:
        name = part.split()[0]
        if "*" not in name and "?" not in name:
            names.add(name)
    return names


def test_subset_without_hbond_partners_drops_hbond_style(tmp_path):
    text = _subset(tmp_path, {"C_3", "C_R", "H"})
    assert "hbond/dreiding" not in text
    assert "pair_style      hybrid/overlay lj/cut/coul/long 10.0" in text
    # angle rules with a leading wildcard are kept (sp2/aromatic centres)
    assert "@angle:_R " in text
    masses = {l.split()[0][len("@atom:"):] for l in text.splitlines()
              if l.strip().startswith("@atom:") and len(l.split()) == 2}
    assert _explicit_atom_types(text) <= masses


def test_subset_with_donors_keeps_hbond_terms(tmp_path):
    used = {"C_3", "C_2", "H", "H_HB", "N_R_d2_hd", "O_2_ha"}
    text = _subset(tmp_path, used)
    assert "hbond/dreiding/lj 4 6 6.5 90 lj/cut/coul/long" in text
    hb = [l for l in text.splitlines() if "hbond/dreiding/lj @atom:H_HB" in l]
    assert len(hb) == 3  # hd-hd (i and j), hd-ha
    # amide C-N torsion: the bond joins two monomers in nylon, so it is in
    # no monomer bond graph; the subset must keep it anyway
    assert "@dihedral:N_R_d2w-C_2 " in text
    assert _explicit_atom_types(text) <= used
