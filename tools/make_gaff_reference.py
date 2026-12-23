#!/usr/bin/env python3
"""
Regenerate ``tests/data/gaff_reference_types.json`` with AmberTools.

The fixture holds antechamber's GAFF and GAFF2 atom types for a set of
polymer-relevant molecules and solvents. ``tests/unit/test_gaff_typing.py``
checks the SMARTS tables (``tools/generate_gaff_fdefn.py``) against it
without needing AmberTools.

Atom order is that of ``Chem.AddHs(Chem.MolFromSmiles(smiles))``.
Molecules antechamber cannot type with the bundled .lt files (e.g. Si) are
listed under "untypable".

Usage (from the repository root, with antechamber on PATH or AMBERHOME set):

    python tools/make_gaff_reference.py "AmberTools 26.0 (conda-forge)"

The optional argument records the AmberTools version in the fixture.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rdkit import Chem  # noqa: E402

from AutoPoly.forcefields.antechamber_typing import AntechamberTyper  # noqa: E402
from AutoPoly.monomers.monomer_generator import AtomTypingError  # noqa: E402

OUT = ROOT / "tests" / "data" / "gaff_reference_types.json"

MOLECULES = [
    ('methane', 'C'),
    ('ethane', 'CC'),
    ('butane', 'CCCC'),
    ('hexane', 'CCCCCC'),
    ('isobutane', 'CC(C)C'),
    ('neopentane', 'CC(C)(C)C'),
    ('pp_trimer', 'CC(C)CC(C)CC(C)C'),
    ('ethylene', 'C=C'),
    ('propene', 'C=CC'),
    ('butadiene', 'C=CC=C'),
    ('isoprene', 'C=C(C)C=C'),
    ('cis_2_butene', 'C/C=C\\C'),
    ('benzene', 'c1ccccc1'),
    ('toluene', 'Cc1ccccc1'),
    ('ethylbenzene', 'CCc1ccccc1'),
    ('styrene', 'C=Cc1ccccc1'),
    ('ps_dimer', 'CC(c1ccccc1)CC(C)c1ccccc1'),
    ('naphthalene', 'c1ccc2ccccc2c1'),
    ('biphenyl', 'c1ccc(cc1)-c1ccccc1'),
    ('water', 'O'),
    ('methanol', 'CO'),
    ('ethanol', 'CCO'),
    ('phenol', 'Oc1ccccc1'),
    ('ethylene_glycol', 'OCCO'),
    ('dimethyl_ether', 'COC'),
    ('diethyl_ether', 'CCOCC'),
    ('peo_dimer', 'COCCOC'),
    ('thf', 'C1CCOC1'),
    ('dioxane', 'C1COCCO1'),
    ('anisole', 'COc1ccccc1'),
    ('diphenyl_ether', 'c1ccc(cc1)Oc1ccccc1'),
    ('pva_dimer', 'CC(O)CC(O)C'),
    ('acetaldehyde', 'CC=O'),
    ('acetone', 'CC(C)=O'),
    ('acetic_acid', 'CC(=O)O'),
    ('methyl_acetate', 'CC(=O)OC'),
    ('ethyl_acetate', 'CCOC(C)=O'),
    ('methyl_isobutyrate', 'CC(C)C(=O)OC'),
    ('mma', 'C=C(C)C(=O)OC'),
    ('pmma_dimer', 'CC(C)(C(=O)OC)CC(C)(C)C(=O)OC'),
    ('methyl_acrylate', 'C=CC(=O)OC'),
    ('acrylic_acid', 'C=CC(=O)O'),
    ('dimethyl_carbonate', 'COC(=O)OC'),
    ('diphenyl_carbonate', 'O=C(Oc1ccccc1)Oc1ccccc1'),
    ('methyl_benzoate', 'COC(=O)c1ccccc1'),
    ('dmt', 'COC(=O)c1ccc(cc1)C(=O)OC'),
    ('benzophenone', 'O=C(c1ccccc1)c1ccccc1'),
    ('pla_dimer', 'CC(O)C(=O)OC(C)C(=O)OC'),
    ('lactide', 'CC1OC(=O)C(C)OC1=O'),
    ('caprolactone', 'O=C1CCCCCO1'),
    ('methylamine', 'CN'),
    ('dimethylamine', 'CNC'),
    ('trimethylamine', 'CN(C)C'),
    ('aniline', 'Nc1ccccc1'),
    ('acetamide', 'CC(N)=O'),
    ('nma', 'CNC(C)=O'),
    ('dmf', 'CN(C)C=O'),
    ('dmac', 'CN(C)C(C)=O'),
    ('nmp', 'CN1CCCC1=O'),
    ('caprolactam', 'O=C1CCCCCN1'),
    ('nylon6_frag', 'CC(=O)NCCCCCC(=O)NC'),
    ('acetanilide', 'CC(=O)Nc1ccccc1'),
    ('urea', 'NC(N)=O'),
    ('methyl_carbamate', 'COC(N)=O'),
    ('urethane_frag', 'CNC(=O)OC'),
    ('n_methylphthalimide', 'CN1C(=O)c2ccccc2C1=O'),
    ('acetonitrile', 'CC#N'),
    ('pan_dimer', 'CC(C#N)CC(C)C#N'),
    ('pyridine', 'c1ccncc1'),
    ('pyrrole', 'c1cc[nH]c1'),
    ('imidazole', 'c1c[nH]cn1'),
    ('nitromethane', 'C[N+](=O)[O-]'),
    ('nitrobenzene', '[O-][N+](=O)c1ccccc1'),
    ('vinylpyrrolidone', 'C=CN1CCCC1=O'),
    ('furan', 'c1ccoc1'),
    ('thiophene', 'c1ccsc1'),
    ('methanethiol', 'CS'),
    ('dimethyl_sulfide', 'CSC'),
    ('dmso', 'CS(C)=O'),
    ('dimethyl_sulfone', 'CS(C)(=O)=O'),
    ('diphenyl_sulfone', 'O=S(=O)(c1ccccc1)c1ccccc1'),
    ('dimethyl_disulfide', 'CSSC'),
    ('chloroform', 'ClC(Cl)Cl'),
    ('dcm', 'ClCCl'),
    ('ccl4', 'ClC(Cl)(Cl)Cl'),
    ('chlorobenzene', 'Clc1ccccc1'),
    ('fluorobenzene', 'Fc1ccccc1'),
    ('vinyl_chloride', 'C=CCl'),
    ('pvc_dimer', 'CC(Cl)CC(C)Cl'),
    ('pvdf_dimer', 'CC(F)(F)CC(C)(F)F'),
    ('ptfe_frag', 'FC(F)(F)C(F)(F)C(F)(F)C(F)(F)F'),
    ('trifluorotoluene', 'FC(F)(F)c1ccccc1'),
    ('bromobenzene', 'Brc1ccccc1'),
    ('iodomethane', 'CI'),
    ('hmds', 'C[Si](C)(C)O[Si](C)(C)C'),
    ('tms_methane', 'C[Si](C)(C)C'),
    ('trimethyl_phosphate', 'COP(=O)(OC)OC'),
    ('propyne', 'CC#C'),
    ('diacetylene', 'C#CC#C'),
    ('phenylacetylene', 'C#Cc1ccccc1'),
    ('acrylonitrile', 'C=CC#N'),
    ('hexatriene', 'C=CC=CC=C'),
    ('acrolein', 'C=CC=O'),
    ('benzoquinone', 'O=C1C=CC(=O)C=C1'),
    ('maleic_anhydride', 'O=C1OC(=O)C=C1'),
    ('maleimide', 'O=C1NC(=O)C=C1'),
    ('pyridone', 'O=c1cccc[nH]1'),
    ('cyclopentadiene', 'C1=CCC=C1'),
    ('guanidine', 'NC(N)=N'),
    ('methanesulfonamide', 'CS(N)(=O)=O'),
    ('tetramethylammonium', 'C[N+](C)(C)C'),
    ('methylammonium', 'C[NH3+]'),
    ('acetate', 'CC(=O)[O-]'),
    ('cyclopropane', 'C1CC1'),
    ('cyclobutane', 'C1CCC1'),
    ('cyclopropene', 'C1=CC1'),
    ('oxirane', 'C1CO1'),
    ('oxetane', 'C1COC1'),
    ('aziridine', 'C1CN1'),
    ('thiirane', 'C1CS1'),
    ('dimethylaniline', 'CN(C)c1ccccc1'),
    ('n_methylaniline', 'CNc1ccccc1'),
    ('imine', 'CC=NC'),
    ('enamine', 'CN(C)C=C'),
    ('pyrimidine', 'c1cncnc1'),
    ('oxazole', 'c1cocn1'),
    ('n_methylpyrrole', 'Cn1cccc1'),
    ('indole', 'c1ccc2[nH]ccc2c1'),
    ('benzofuran', 'c1ccc2occc2c1'),
    ('quinoline', 'c1ccc2ncccc2c1'),
    ('terphenyl', 'c1ccc(cc1)-c1ccc(cc1)-c1ccccc1'),
    ('stilbene', 'C(=Cc1ccccc1)c1ccccc1'),
    ('acetyl_chloride', 'CC(Cl)=O'),
    ('thioacetone', 'CC(C)=S'),
    ('methyl_isocyanate', 'CN=C=O'),
    ('trimethylphosphine', 'CP(C)C'),
    ('tmp_oxide', 'CP(C)(C)=O'),
    ('triphenylphosphate', 'O=P(Oc1ccccc1)(Oc1ccccc1)Oc1ccccc1'),
    ('ethyl_vinyl_ether', 'CCOC=C'),
    ('vinyl_acetate', 'CC(=O)OC=C'),
    ('methyl_vinyl_ketone', 'CC(=O)C=C'),
    ('bpa', 'CC(C)(c1ccc(O)cc1)c1ccc(O)cc1'),
    ('pmda_imide', 'CN1C(=O)c2cc3C(=O)N(C)C(=O)c3cc2C1=O'),
    ('peek_frag', 'O=C(c1ccc(Oc2ccccc2)cc1)c1ccccc1'),
    ('epoxy_glycidyl', 'COCC1CO1'),
    ('isocyanurate', 'O=c1n(C)c(=O)n(C)c(=O)n1C'),
    ('azobenzene', 'c1ccc(cc1)N=Nc1ccccc1'),
    ('ammonia', 'N'),
    ('hydrazine', 'NN'),
    ('dimethyl_sulfate', 'COS(=O)(=O)OC'),
    ('thiophenol', 'Sc1ccccc1'),
    ('diphenyl_sulfide', 'c1ccc(cc1)Sc1ccccc1'),
    ('dmac_vinyl', 'C=CC(=O)N(C)C'),
    ('cyanoacrylate', 'C=C(C#N)C(=O)OC'),
]


def _types(typer, smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    typer.assign_atom_types(mol)
    return " ".join(a.GetProp("AtomType")[len("@atom:"):] for a in mol.GetAtoms())


def main():
    typers = {ff: AntechamberTyper(ff) for ff in ("gaff", "gaff2")}
    version = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    molecules, untypable = [], {}
    for name, smiles in MOLECULES:
        entry = {"name": name, "smiles": smiles}
        try:
            for ff, typer in typers.items():
                entry[ff] = _types(typer, smiles)
        except AtomTypingError as e:
            untypable[name] = {"smiles": smiles, "reason": str(e)}
            continue
        molecules.append(entry)
    data = {
        "description": "antechamber GAFF/GAFF2 atom types; atom order of "
                       "Chem.AddHs(Chem.MolFromSmiles(smiles)). Regenerate "
                       "with tools/make_gaff_reference.py.",
        "antechamber": version,
        "molecules": molecules,
        "untypable": untypable,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT}: {len(molecules)} molecules, "
          f"{len(untypable)} untypable")


if __name__ == "__main__":
    main()
