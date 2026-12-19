"""
COMPASS atom typing (AutoPoly/extern/rdlt_data/compass_lt.fdefn) and the
COMPASS parameter subset written by ForceFieldManager.make_compass_subset.

* The committed table is the output of tools/generate_compass_fdefn.py.
* Every emitted type is an atom type of compass_published.lt, on an atom of
  the right element.
* The table only types chemistry that compass_published.lt parameterizes:
  every typed test molecule has bond and angle parameters for all of its
  bonds and angles, and a bond increment for every bond.  The rest raises
  AtomTypingError.
* The subset declares exactly the used atom types (replace{} and Data
  Masses: moltemplate numbers every type of the replace{} block, so an extra
  entry leaves the Masses section of system.data incomplete) and keeps every
  bond, angle and dihedral definition that applies to them, including the
  wildcard ones.
"""

import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest
from rdkit import Chem

from AutoPoly.forcefields.partial_charges import BondIncrementCharges
from AutoPoly.monomers.monomer_generator import AtomTypingError, SMARTSTyper
from AutoPoly.pipeline.smoke import lammps_executable

REPO = Path(__file__).resolve().parent.parent.parent
EXTERN = REPO / "AutoPoly" / "extern"
LT = EXTERN / "moltemplate" / "force_fields" / "compass_published.lt"
FDEFN = EXTERN / "rdlt_data" / "compass_lt.fdefn"


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load_tool("generate_compass_fdefn")

# The GAFF and OPLS-AA test molecules (typed or not by OPLS-AA) plus the
# COMPASS-specific ones of the generator.
_OPLS = json.loads((REPO / "tests" / "data" / "opls_reference_types.json").read_text())
MOLECULES = dict(
    [(m["name"], m["smiles"]) for m in _OPLS["molecules"]]
    + [(name, m["smiles"]) for name, m in _OPLS["untypable"].items()]
    + GEN.EXTRA_MOLECULES
)


@pytest.fixture(scope="module")
def typer():
    return SMARTSTyper("compass", verbose=False)


@pytest.fixture(scope="module")
def params():
    return GEN.CompassParameters(LT)


def _typed(typer, smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    typer.assign_atom_types(mol)
    return mol


def _types(mol):
    return [a.GetProp("AtomType")[len("@atom:"):] for a in mol.GetAtoms()]


@pytest.fixture(scope="module")
def typed_molecules(typer):
    """{name: typed mol} for the test molecules the table types."""
    out = {}
    for name, smiles in MOLECULES.items():
        try:
            out[name] = _typed(typer, smiles)
        except AtomTypingError:
            pass
    return out


def test_committed_table_matches_generator():
    assert FDEFN.read_text() == GEN.render(GEN.compass_rules())


def test_table_types_are_compass_types(typer, params):
    emitted = set(re.findall(r"DefineFeature @atom:(\S+)", FDEFN.read_text()))
    masses = set(re.findall(r"^\s*@atom:(\S+)\s+[\d.]+", LT.read_text(), re.M))
    assert emitted
    assert not emitted - set(params.full_name)
    assert not emitted - masses
    assert not {"@atom:" + t for t in emitted} - set(typer.charge_dict)


def test_typed_atoms_have_the_element_of_their_type(typed_molecules, params):
    wrong = [f"{name}: {a.GetSymbol()}{a.GetIdx()} -> {t} ({params.element[t]})"
             for name, mol in typed_molecules.items()
             for a, t in zip(mol.GetAtoms(), _types(mol))
             if params.element[t] != a.GetSymbol()]
    assert not wrong, "\n".join(wrong)


def test_typed_molecules_have_bond_and_angle_parameters(typed_molecules, params):
    """moltemplate stops on a bond without parameters ("No bond types
    defined"); a missing angle leaves a bending term out of the model."""
    wrong = []
    for name, mol in typed_molecules.items():
        missing = params.missing(mol)
        for kind in ("bond", "angle"):
            if missing[kind]:
                wrong.append(f"{name}: no {kind} " + ", ".join(
                    "-".join(s) for s in sorted(missing[kind])))
    assert not wrong, "\n".join(wrong)


def test_typed_molecules_have_bond_increments(typed_molecules):
    increments = BondIncrementCharges(LT)
    wrong = {}
    for name, mol in typed_molecules.items():
        charges, missing = increments.charges(mol)
        if missing or abs(sum(charges)) > 1e-9:
            wrong[name] = (missing, sum(charges))
    assert not wrong


def test_coverage_of_the_test_molecules(typed_molecules):
    # 71 of the GAFF/OPLS-AA molecules + 18 COMPASS-specific ones (gases,
    # azides, nitrates, phosphazenes, imides, siloxanes)
    assert len(typed_molecules) == 89


@pytest.mark.parametrize("smiles, types", [
    # sp3 carbon classes of the .frc templates (c43, c44, c4o, c41o, c43o)
    ("CC(C)C", "c4 c43 c4 c4"),
    ("CC(C)(C)C", "c4 c44 c4 c4 c4"),
    ("CO", "c41o o2h h1 h1 h1 h1o"),
    ("CCO", "c4 c4o o2h h1 h1 h1 h1 h1 h1o"),
    ("CC(C)O", "c4 c43o c4 o2h"),
    ("COC", "c41o o2e c41o"),
    ("COc1ccccc1", "c41o o2e c3a"),
    ("Oc1ccccc1", "o2h c3a"),
    # acetate esters
    ("CC(=O)OC", "c4 c3prime o1= o2s c41o"),
    ("CC(=O)OC(C)C", "c4 c3prime o1= o2s c4o c4 c4"),
    # N-aryl imide (RDKit perceives neither ring as aromatic here)
    ("O=C1N(c2ccccc2)C(=O)c2ccccc12", "o1= c3prime n3m c3a"),
    # nitro, nitrate, azide
    ("C[N+](=O)[O-]", "c4 n3o o12 o12"),
    ("c1ccc(cc1)[N+](=O)[O-]", "c3a c3a c3a c3a c3a c3a n3o o12 o12"),
    ("CO[N+](=O)[O-]", "c4o o2n n3o o12 o12"),
    ("CN=[N+]=[N-]", "c4z n2z n2t n1z"),
    # silanes and siloxanes: si4c only with an O neighbour
    ("C[Si](C)(C)C", "c4 si4 c4 c4 c4"),
    ("C[Si](C)(C)O[Si](C)(C)C", "c4 si4c c4 c4 o2z si4c"),
    # phosphazene
    ("CP1(C)=NP(C)(C)=NP(C)(C)=N1", "c4 p4= c4 n2= p4="),
    # gases
    ("O=C=O", "o1=star c2= o1=star"),
    ("S=C=S", "s1= c2= s1="),
    ("O=S=O", "o1= s2= o1="),
    ("N#N", "n1n n1n"),
    ("[H][H]", "h1h h1h"),
])
def test_selected_types(typer, smiles, types):
    got = _types(_typed(typer, smiles))
    assert " ".join(got[:len(types.split())]) == types


@pytest.mark.parametrize("name, smiles", [
    # no COMPASS type in compass_published.lt
    ("chloroform", "ClC(Cl)Cl"), ("ethylene", "C=C"), ("acetone", "CC(C)=O"),
    ("methylamine", "CN"), ("acetonitrile", "CC#N"), ("pyridine", "c1ccncc1"),
    ("dmso", "CS(C)=O"), ("furan", "c1ccoc1"),
    # types exist, bond parameters do not (h1-o2h-h1, c3prime-o2h,
    # h1-c3prime, h1-o2z, c4-o2z)
    ("water", "O"), ("acetic_acid", "CC(=O)O"), ("methyl_formate", "COC=O"),
    ("trimethylsilanol", "C[Si](C)(C)O"), ("methoxytrimethylsilane", "CO[Si](C)(C)C"),
    # bonds exist, angle parameters do not
    ("pmma_dimer", "CC(C)(C(=O)OC)CC(C)(C)C(=O)OC"),   # c3prime-c44-c4
    ("ethyl_propionate", "CCOC(=O)CC"),                 # c3prime-c4-c4
    ("methyl_benzoate", "COC(=O)c1ccccc1"),             # c3a-c3prime-o2s
    ("dmac", "CN(C)C(C)=O"),                            # c4-n3m-c3prime
    ("n_methylphthalimide", "CN1C(=O)c2ccccc2C1=O"),    # c4-n3m-c3prime
    ("nitroethane", "CC[N+](=O)[O-]"),                  # c4-c4-n3o
    ("phenyltrimethylsilane", "C[Si](C)(C)c1ccccc1"),   # c3a-si4-c4
    ("acetic_anhydride", "CC(=O)OC(C)=O"),              # c3prime-o2s-c3prime
    ("dimethyl_carbonate", "COC(=O)OC"),                # no c3' template
    # P(III) is not a phosphazene P
    ("trimethylphosphine", "CP(C)C"),
])
def test_untypable_molecules_raise(typer, name, smiles):
    with pytest.raises(AtomTypingError, match="match no compass atom-type rule"):
        _typed(typer, smiles)


# ---------------------------------------------------------------------------
# Parameter subset
# ---------------------------------------------------------------------------
def _make_subset(tmp_path, mol):
    """compass_published.lt subset for one typed molecule (as a monomer)."""
    from AutoPoly.forcefields.force_field import ForceFieldManager

    atoms = "\n".join(
        f"    $atom:A{a.GetIdx() + 1} $mol:. @atom:{t} 0.0 0.0 0.0 0.0"
        for a, t in zip(mol.GetAtoms(), _types(mol)))
    monomer = tmp_path / "monomer.lt"
    monomer.write_text(
        "Monomer inherits COMPASS {\n"
        f'  write("Data Atoms") {{\n{atoms}\n  }}\n'
        "}\n")
    manager = ForceFieldManager(str(tmp_path), str(EXTERN),
                                str(EXTERN / "moltemplate" / "src"), "compass",
                                monomer_files=[str(monomer)])
    manager.make_compass_subset()
    return tmp_path / "compass_published.lt"


@pytest.mark.parametrize("smiles", [
    "CCCCCC",                              # PE: types c4, h1
    "CC(c1ccccc1)CC(C)c1ccccc1",           # PS
    "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C",  # PDMS
    "CC(CC(C)OC(C)=O)OC(C)=O",             # PVAc
    "O=C1N(c2ccc(Oc3ccccc3)cc2)C(=O)c2ccccc12",
    "CCO[N+](=O)[O-]",
    "CP1(C)=NP(C)(C)=NP(C)(C)=N1",
])
def test_subset_declares_the_used_types_and_keeps_their_terms(
        tmp_path, typer, params, smiles):
    mol = _typed(typer, smiles)
    used = set(_types(mol))
    subset_path = _make_subset(tmp_path, mol)
    text = subset_path.read_text()
    subset = GEN.CompassParameters(subset_path)

    masses_block = re.search(r'write_once\("Data Masses"\)\s*\{(.*?)\n\s*\}', text, re.S)[1]
    masses = set(re.findall(r"@atom:(\S+)\s+[\d.]+", masses_block))
    assert set(subset.full_name) == used
    assert masses == used
    assert {subset.full_name[t] for t in used} == {params.full_name[t] for t in used}
    # one same-type pair_coeff per used type
    assert len(re.findall(r"^\s*pair_coeff ", text, re.M)) == len(used)
    # every bond, angle and dihedral term of the full file is still found
    # (the old class filter dropped the wildcard dihedrals, e.g. X-c4-c4-X)
    assert subset.missing(mol) == params.missing(mol)


def test_subset_keeps_wildcard_dihedrals(tmp_path, typer):
    text = _make_subset(tmp_path, _typed(typer, "CCCC")).read_text()
    assert "@dihedral:X~c4~c4~X" in text
    assert "dihedral_coeff @dihedral:X~c4~c4~X" in text


def test_subset_rejects_types_missing_from_compass(tmp_path):
    from AutoPoly.core.exceptions import WorkflowError

    mol = Chem.AddHs(Chem.MolFromSmiles("C"))
    for atom in mol.GetAtoms():
        atom.SetProp("AtomType", "@atom:c3" if atom.GetAtomicNum() == 6 else "@atom:h1")
    with pytest.raises(WorkflowError, match=r"\['c3'\] are not defined"):
        _make_subset(tmp_path, mol)


# ---------------------------------------------------------------------------
# End to end: moltemplate (bundled) and, with a LAMMPS binary, run 0
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pe_project(tmp_path_factory):
    from AutoPoly import Polymer, System, generate
    from AutoPoly.pipeline.geometry import GeometryConfig

    out = tmp_path_factory.mktemp("compass_e2e")
    generate(System(out=str(out)), "pe",
             [Polymer(chain_num=2, sequence=["CC[*]"] + ["[*]CC[*]"] * 4 + ["[*]CC"])],
             force_field="compass", box_size=40.0, rng_seed=7,
             geometry_config=GeometryConfig(use_mc_chain_growth=False))
    return out / "pe"


def test_built_data_file_has_a_mass_for_every_atom_type(pe_project):
    data = (pe_project / "system.data").read_text()
    n_types = int(re.search(r"^\s*(\d+)\s+atom types", data, re.M)[1])
    masses = re.search(r"\nMasses\s*\n\s*\n(.*?)\n\s*\n", data, re.S)[1]
    assert n_types == 2
    assert sorted(int(line.split()[0]) for line in masses.splitlines()) == [1, 2]
    charges = [float(line.split()[3]) for line in
               re.search(r"\nAtoms.*?\n\s*\n(.*?)\n\s*\n", data, re.S)[1].splitlines()]
    assert round(sum(charges), 10) == 0


@pytest.mark.skipif(lammps_executable() is None, reason="no LAMMPS binary on PATH")
def test_built_system_runs_in_lammps(pe_project):
    (pe_project / "in.run0").write_text(
        "include system.in.init\nread_data system.data\n"
        "include system.in.settings\nrun 0\n")
    proc = subprocess.run(
        [lammps_executable(), "-in", "in.run0", "-log", "log.run0", "-screen", "none"],
        cwd=pe_project, capture_output=True, text=True, timeout=600)
    log = (pe_project / "log.run0").read_text()
    assert proc.returncode == 0, log[-2000:]
    assert "ERROR" not in log
