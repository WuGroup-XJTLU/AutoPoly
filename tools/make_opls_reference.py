#!/usr/bin/env python3
"""
Regenerate ``tests/data/opls_reference_types.json``.

For every molecule in ``tools/make_gaff_reference.MOLECULES`` and
``tools/opls_molecules.EXTRA_MOLECULES`` the fixture records

* ``types``: the OPLS-AA types assigned by the committed SMARTS table
  (``AutoPoly/extern/rdlt_data/opls_lt_2024.fdefn``);
* ``net_charge``: the sum of the per-type ``oplsaa.lt`` charges;
* ``analog``: the ANALOG rules that fired (types borrowed from a related
  molecule; such molecules need not be neutral and are neutralized when
  AutoPoly writes the monomer files);
* ``foyer``: foyer's OPLS-AA types, when foyer is installed (otherwise the
  previous fixture's foyer types are kept), as an independent reference.

``tests/unit/test_opls_typing.py`` checks the table against this fixture,
so a change to the generator shows up as a reviewed fixture diff.  Molecules
the table does not cover are listed under "untypable".

Atom order is that of ``Chem.AddHs(Chem.MolFromSmiles(smiles))``.

Usage (from the repository root):

    python tools/make_opls_reference.py

The script also prints how the table differs from foyer, type by type.  The
remaining differences are deliberate (OPLS/2020 hydrocarbon and ether types,
the dedicated urea/imide/carbonate/tertiary-amide types of oplsaa.lt, ...).
"""
import collections
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rdkit import Chem  # noqa: E402

from AutoPoly.monomers.monomer_generator import (  # noqa: E402
    AtomTypingError,
    SMARTSTyper,
)
from tools.generate_opls_fdefn import opls_rules  # noqa: E402
from tools.make_gaff_reference import MOLECULES  # noqa: E402
from tools.opls_molecules import EXTRA_MOLECULES  # noqa: E402

OUT = ROOT / "tests" / "data" / "opls_reference_types.json"

# foyer's oplsaa.xml uses the classic hydrocarbon/halide types where
# oplsaa.lt has OPLS/2020 (or renumbered) types with the same role.
FOYER_EQUIVALENT = {
    "135": {"54", "55", "56"}, "136": {"57"}, "137": {"58"}, "139": {"59"},
    "140": {"60"}, "148": {"61"}, "149": {"62"}, "515": {"63"}, "516": {"64"},
    "970": {"151"}, "971": {"152"}, "972": {"153"},
}


def analog_rules(mol, compiled):
    """'<element><index>:<type>:<note>' for atoms whose first match is ANALOG."""
    first = {}
    for type_, query, note, analog in compiled:
        for match in mol.GetSubstructMatches(query, uniquify=False, maxMatches=100000):
            first.setdefault(match[0], (type_, note, analog))
    return [
        f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}:{t}:{note}"
        for i, (t, note, analog) in sorted(first.items()) if analog
    ]


def foyer_types(smiles_list):
    """{smiles: 'type type ...' or None}; None for all when foyer is missing."""
    try:
        warnings.filterwarnings("ignore")
        from foyer import Forcefield
        from foyer.atomtyper import find_atomtypes
        from foyer.topology_graph import TopologyGraph
    except ImportError:
        return None, None
    import foyer

    ff = Forcefield(name="oplsaa")
    out = {}
    for smiles in smiles_list:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        graph = TopologyGraph()
        for a in mol.GetAtoms():
            graph.add_atom(name=f"{a.GetSymbol()}{a.GetIdx()}", index=a.GetIdx(),
                           atomic_number=a.GetAtomicNum(), symbol=a.GetSymbol())
        for b in mol.GetBonds():
            graph.add_bond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        try:
            found = find_atomtypes(graph, ff)
        except Exception:  # foyer raises for any atom it cannot type
            out[smiles] = None
            continue
        out[smiles] = " ".join(
            found[i]["atomtype"].replace("opls_", "") for i in range(mol.GetNumAtoms())
        )
    return out, f"foyer {foyer.__version__}"


def main():
    typer = SMARTSTyper("oplsaa", verbose=False)
    compiled = [(t, Chem.MolFromSmarts(f"[$({s})]"), note, analog)
                for t, s, note, analog in opls_rules()]
    names = MOLECULES + EXTRA_MOLECULES
    assert len({n for n, _ in names}) == len(names), "duplicate molecule names"

    previous = json.loads(OUT.read_text()) if OUT.is_file() else {}
    old_foyer = {m["smiles"]: m.get("foyer") for m in previous.get("molecules", [])}
    foyer, foyer_version = foyer_types([s for _, s in names])
    if foyer is None:
        foyer, foyer_version = old_foyer, previous.get("foyer", "unknown")

    molecules, untypable = [], {}
    for name, smiles in names:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        try:
            typer.assign_atom_types(mol)
        except AtomTypingError as e:
            untypable[name] = {"smiles": smiles, "reason": str(e).splitlines()[0]}
            continue
        types = [a.GetProp("AtomType")[len("@atom:"):] for a in mol.GetAtoms()]
        charge = sum(typer.charge_dict["@atom:" + t] for t in types)
        molecules.append({
            "name": name,
            "smiles": smiles,
            "types": " ".join(types),
            "net_charge": round(charge, 6),
            "formal_charge": Chem.GetFormalCharge(mol),
            "analog": analog_rules(mol, compiled),
            "foyer": foyer.get(smiles),
        })

    data = {
        "description": "OPLS-AA types from the SMARTS table "
                       "(tools/generate_opls_fdefn.py) with foyer's types for "
                       "comparison; atom order of Chem.AddHs(Chem.MolFromSmiles"
                       "(smiles)). Regenerate with tools/make_opls_reference.py.",
        "foyer": foyer_version,
        "molecules": molecules,
        "untypable": untypable,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT}: {len(molecules)} molecules, {len(untypable)} untypable")
    report(molecules)


def report(molecules):
    """Print the type pairs where the table and foyer differ."""
    pairs = collections.Counter()
    examples = collections.defaultdict(list)
    compared = 0
    for m in molecules:
        if not m["foyer"]:
            continue
        compared += 1
        for ours, theirs in zip(m["types"].split(), m["foyer"].split()):
            if ours == theirs or ours in FOYER_EQUIVALENT.get(theirs, ()):
                continue
            pairs[(theirs, ours)] += 1
            if m["name"] not in examples[(theirs, ours)]:
                examples[(theirs, ours)].append(m["name"])
    print(f"compared with foyer: {compared} molecules; differing type pairs:")
    for (theirs, ours), n in sorted(pairs.items()):
        print(f"  foyer {theirs:>5} -> {ours:>5}  x{n:<3d} "
              f"{', '.join(examples[(theirs, ours)][:4])}")


if __name__ == "__main__":
    main()
