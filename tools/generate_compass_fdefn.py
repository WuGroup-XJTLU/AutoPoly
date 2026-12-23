#!/usr/bin/env python3
"""
Generate the COMPASS SMARTS feature-definition table (compass_lt.fdefn).

The bundled ``compass_published.lt`` is moltemplate's conversion of the
*published* COMPASS parameters collected by Materials Design (Sun, J. Phys.
Chem. B 1998, 102, 7338 and the follow-up papers listed at the end of the
file: siloxanes, ethers/alcohols, phosphazenes, small gases, nitrate esters,
imides, secondary/tertiary alcohols, azides).  It has 45 atom types and no
parameters for many common groups (alkenes, ketones, acids, amines,
halogens, sulfur except SO2/CS2, ...).

Each rule below follows the atom-type templates and precedence tree of the
original .frc file (reproduced as comments at the end of
compass_published.lt), restricted to environments for which the file has
bond and angle parameters.  Chemistry outside that set has no rule, so
typing stops with an error instead of producing a system that moltemplate
cannot build ("No bond types defined") or that silently lacks angle terms.

Conventions:

* Rules are tried in order and the *first* match wins (descending family
  priorities, as for the GAFF and OPLS-AA tables).
* sp3 carbon bonded to an O (template ``c4o``, the "alpha carbon" of the
  ether/alcohol parameter sets) takes precedence over ``c43``/``c44``; the
  .frc precedence tree puts them side by side, and only their LJ
  parameters differ (all four share the c4 bonded classes).
* Charges are not part of the table: stage 2 sums the bond increments of
  compass_published.lt per atom (AutoPoly/forcefields/partial_charges.py).

Usage (from the repository root):

    python tools/generate_compass_fdefn.py [--report]

``--report`` types the test molecules (tools/make_gaff_reference.py,
tools/opls_molecules.py and EXTRA_MOLECULES below) and lists the bond,
angle and dihedral parameters compass_published.lt lacks for them
(needs RDKit).  ``tests/unit/test_compass_typing.py`` checks that the
committed table equals this script's output.
"""
import fnmatch
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "AutoPoly" / "extern" / "rdlt_data" / "compass_lt.fdefn"
LT = ROOT / "AutoPoly" / "extern" / "moltemplate" / "force_fields" / "compass_published.lt"

# Two-connected O bonded to a carbonyl C (ester/carbonate/anhydride O).
ACYL_O = "$([OX2][#6X3]=[OX1])"


def r(t, smarts, note=""):
    """One rule: COMPASS type, SMARTS (typed atom first), note."""
    return (t, smarts, note)


def compass_rules():
    return [
        # ---------------------------------------------------------- gases
        r("he", "[He]", "helium"),
        r("ne", "[Ne]", "neon"),
        r("ar", "[Ar]", "argon"),
        r("kr", "[Kr]", "krypton"),
        r("xe", "[Xe]", "xenon"),
        r("h1h", "[#1][#1]", "H in H2"),
        r("c1o", "[#6X1]~[#8X1]", "C in CO"),
        r("o1c", "[#8X1]~[#6X1]", "O in CO"),
        r("c2=", "[#6X2](=[OX1,SX1])=[OX1,SX1]", "C in CO2 and CS2"),
        r("o1=star", "[OX1]=[#6X2]=[OX1]", "O in CO2"),
        r("s1=", "[SX1]=[#6X2]=[SX1]", "S in CS2"),
        r("s2=", "[SX2](=[OX1])=[OX1]", "S in SO2"),
        r("n1n", "[#7X1]#[#7X1]", "N in N2"),
        r("o1o", "[#8X1]=[#8X1]", "O in O2"),
        r("n1o", "[#7X1]~[#8X1]", "N in NO"),
        r("o1n", "[#8X1]~[#7X1]", "O in NO"),
        r("n2o", "[#7X2](~[OX1])~[OX1]", "N in NO2"),
        # ------------------------------------------- nitro groups, nitrates
        # c4-c4-n3o (nitroethane) and c4-c43-n3o have no angle parameters
        r("n3o", "[#7X3+;$([#7](=[OX1])[OX1-]);$([#7][CH3,c,OX2])]",
          "N in nitromethane, nitroarenes and nitrate esters"),
        r("o12", "[OX1;$([OX1-][#7X3+]=[OX1]),$([OX1]=[#7X3+][OX1-])]",
          "O in nitro groups and nitrate esters (-NO2)"),
        r("o2n", "[OX2]([#6])[#7X3+](=[OX1])[OX1-]", "O in nitrate esters (C-O-NO2)"),
        # ------------------------------------------------------- azides
        r("n1z", "[#7X1-]=[#7X2+]=[#7X2]", "N, terminal atom in -N3"),
        r("n2t", "[#7X2+](=[#7X1-])=[#7X2]", "N, central atom in -N3"),
        r("n2z", "[#7X2](=[#7X2+]=[#7X1-])[CX4,#1]", "N, first atom in -N3"),
        # -------------------------------------------------- phosphazenes
        # P substituents: CH3, aryl or H (no c4-c4-p4= or c3a-p4=-c4 angles)
        r("p4=", "[PX4;$(P(~[#7X2])~[#7X2]);!$(P[CX4;!H3]);!$(P(c)[CX4])]",
          "phosphazene P"),
        r("n2=", "[#7X2](~[PX4])~[PX4]", "phosphazene backbone N"),
        # ------------------------------------------------------- oxygen
        r("o1=", "[OX1]=[#6X3,#7,#16]", "O in C=O (esters, amides, imides), NO2, SO2"),
        r("o2z", "[OX2]([SiX4])[SiX4]", "O in siloxanes"),
        # anhydride O (c3prime-o2s-c3prime has no angle parameters) excluded
        r("o2s", f"[OX2;{ACYL_O};!$(O([#6X3]=[OX1])[#6X3]=[OX1])]([#6])[#6]",
          "ester O"),
        r("o2h", "[OX2H1][CX4,c]", "hydroxyl O (alcohols, phenols)"),
        r("o2e", "[OX2;!a]([CX4,c])[CX4,c]", "ether O"),
        # ----------------------------------------------------- nitrogen
        # N-aryl imides (Ultem/Kapton); N-alkyl amides and imides (DMAc,
        # NMP, N-methylimides) lack the c4-n3m-c3prime and h1-c4-n3m angles
        r("n3m", "[#7X3;H0;$([#7](c)([#6X3]=[OX1])[#6X3]=[OX1])]",
          "N in N-aryl imides"),
        # ------------------------------------------------------- carbon
        r("c4z", "[CX4][#7X2]=[#7X2+]=[#7X1-]", "sp3 C bonded to -N3"),
        r("c43o", "[CX4H1]([OX2H1])([#6])[#6]", "sp3 C in secondary alcohols"),
        r("c41o", "[CX4H3][OX2][#6,#1]", "sp3 C in methanol, methyl ethers/esters"),
        r("c4o", "[CX4][OX2]", "alpha carbon (sp3 C bonded to O)"),
        r("c43", "[CX4H1]([!#1])([!#1])[!#1]", "sp3 C with three heavy atoms attached"),
        r("c44", "[CX4H0]([!#1])([!#1])([!#1])[!#1]", "sp3 C with four heavy atoms attached"),
        r("c4", "[CX4]", "generic sp3 carbon"),
        # acetates and aryl imides only: no c4-c4-c3prime (propionates,
        # acrylates, PMMA), c3a-c3prime-o2s (benzoates, PET) or
        # c4-c3prime-n3m (acetamides) angle parameters
        r("c3prime", "[#6X3;$([#6](=[OX1])([CH3])[OX2]),$([#6](=[OX1])(c)[#7X3])]",
          "carbonyl C in acetate esters and imides"),
        r("c3a", "[c;!$(c=[!#6])]", "aromatic carbon"),
        # ------------------------------------------------------ hydrogen
        r("h1o", "[#1][#8,#7,#9]", "strongly polar H (on O, N, F)"),
        r("h1", "[#1][CX4,c,#14,#15]", "nonpolar H (on sp3/aromatic C, Si, P)"),
        # ------------------------------------------------------- silicon
        # aryl Si only with H/O partners (no c3a-si4-c4 or c3a-si4-c3a angles)
        r("si4c", "[SiX4;$([Si][OX2]);!$([Si][!#6;!#8]);!$([Si](c)[!#1;!#8])]",
          "Si with O and C/O substituents only (siloxanes)"),
        r("si4", "[SiX4;!$([Si](c)[!#1;!#8])]", "generic Si with four bonds"),
    ]


HEADER = """\
# COMPASS atom-typing rules for RDKit (AutoPoly SMARTSTyper)
#
# GENERATED by tools/generate_compass_fdefn.py -- do not edit by hand.
#
# Types are the @atom names of compass_published.lt (published COMPASS
# parameters; Sun, J. Phys. Chem. B 1998, 102, 7338 and follow-ups).  The
# rules follow the .frc type templates, restricted to environments with bond
# and angle parameters in that file.  Rules are tried in order; the first
# match wins (higher Family number = earlier rule).  Charges come from the
# bond increments of compass_published.lt (stage 2), not from this table.
"""


def render(rules):
    n = len(rules)
    lines = [HEADER]
    for k, (t, smarts, note) in enumerate(rules):
        prio = 1000 + (n - k)  # descending: first rule wins
        lines.append(
            f"# {note}\n"
            f"DefineFeature @atom:{t} [$({smarts})]\n"
            f"Family {prio}COMPASS\n"
            "EndFeature\n"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parameter coverage (what moltemplate's "By Type" lookup would find)
# ---------------------------------------------------------------------------
class CompassParameters:
    """
    Bond/angle/dihedral lookup in compass_published.lt.

    Atom types expand to full names (``c41o~pc41o~bc4~ac4~dc4~ic4``) through
    the replace{} lines, and the "By Type" sections match full names with
    wildcard patterns, as moltemplate does.
    """

    _SECTIONS = {
        "bond": "Data Bonds By Type",
        "angle": "Data Angles By Type",
        "dihedral": "Data Dihedrals By Type",
    }

    def __init__(self, lt_path=LT):
        text = Path(lt_path).read_text()
        # one-line "replace{ @atom:c4 @atom:c4~pc4~... }" entries, or the
        # lines of a multi-line replace{} block (AutoPoly's subset file)
        self.full_name = dict(re.findall(
            r"^\s*(?:replace\{\s*)?@atom:(\S+)\s+@atom:(\S+~p\S+)\s*\}?\s*$",
            text, re.M))
        self.element = dict(re.findall(r"#\s+@atom:(\S+)\s+([A-Z][a-z]?)\s+\"", text))
        self.patterns = {}
        for kind, section in self._SECTIONS.items():
            block = re.search(
                r'write_once\("' + re.escape(section) + r'"\)\s*\{(.*?)\n\s*\}',
                text, re.S)[1]
            self.patterns[kind] = [
                re.findall(r"@atom:(\S+)", line.split("#", 1)[0])
                for line in block.splitlines() if "@atom:" in line
            ]
        self._cache = {}

    def covered(self, kind, types):
        """True if some ``kind`` definition matches the type sequence."""
        key = (kind, tuple(types))
        if key not in self._cache:
            names = [self.full_name[t] for t in types]
            self._cache[key] = any(
                all(fnmatch.fnmatchcase(n, p) for n, p in zip(seq, pats))
                for pats in self.patterns[kind]
                for seq in (names, names[::-1])
                if len(pats) == len(seq)
            )
        return self._cache[key]

    def missing(self, mol):
        """{kind: set of type tuples} without parameters in a typed molecule."""
        t = [a.GetProp("AtomType")[len("@atom:"):] for a in mol.GetAtoms()]
        out = {"bond": set(), "angle": set(), "dihedral": set()}
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if not self.covered("bond", (t[i], t[j])):
                out["bond"].add(_canon((t[i], t[j])))
        for a in mol.GetAtoms():
            nbrs = [n.GetIdx() for n in a.GetNeighbors()]
            for x in range(len(nbrs)):
                for y in range(x + 1, len(nbrs)):
                    seq = (t[nbrs[x]], t[a.GetIdx()], t[nbrs[y]])
                    if not self.covered("angle", seq):
                        out["angle"].add(_canon(seq))
        for b in mol.GetBonds():
            j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            for i in (n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors()):
                for l in (n.GetIdx() for n in mol.GetAtomWithIdx(k).GetNeighbors()):
                    if i in (j, k) or l in (j, k) or i == l:
                        continue
                    seq = (t[i], t[j], t[k], t[l])
                    if not self.covered("dihedral", seq):
                        out["dihedral"].add(_canon(seq))
        return out


def _canon(seq):
    return min(tuple(seq), tuple(seq[::-1]))


# Molecules for the COMPASS-specific chemistry (added to the GAFF/OPLS-AA
# reference molecules in --report and in the tests).
EXTRA_MOLECULES = [
    ("methyl_azide", "CN=[N+]=[N-]"),
    ("ethyl_azide", "CCN=[N+]=[N-]"),
    ("methyl_nitrate", "CO[N+](=O)[O-]"),
    ("ethyl_nitrate", "CCO[N+](=O)[O-]"),
    ("hexamethylcyclotriphosphazene", "CP1(C)=NP(C)(C)=NP(C)(C)=N1"),
    ("n_phenylphthalimide", "O=C1N(c2ccccc2)C(=O)c2ccccc12"),
    ("pmda_diphenylimide",
     "O=C1N(c4ccccc4)C(=O)c2cc3C(=O)N(c4ccccc4)C(=O)c3cc12"),
    ("hexaphenylcyclotriphosphazene",
     "c1ccc(cc1)P1(c2ccccc2)=NP(c2ccccc2)(c2ccccc2)=NP(c2ccccc2)(c2ccccc2)=N1"),
    ("kapton_frag",
     "O=C1N(c2ccc(Oc3ccccc3)cc2)C(=O)c2cc3C(=O)N(c4ccccc4)C(=O)c3cc12"),
    ("phenyl_tris_trimethylsiloxy_silane",
     "C[Si](C)(C)O[Si](O[Si](C)(C)C)(O[Si](C)(C)C)c1ccccc1"),
    ("acetic_anhydride", "CC(=O)OC(C)=O"),
    ("octamethylcyclotetrasiloxane", "C[Si]1(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O1"),
    ("carbon_dioxide", "O=C=O"),
    ("carbon_disulfide", "S=C=S"),
    ("sulfur_dioxide", "O=S=O"),
    ("nitrogen", "N#N"),
    ("oxygen", "O=O"),
    ("hydrogen", "[H][H]"),
    ("argon", "[Ar]"),
]


def report():
    from rdkit import Chem

    sys.path.insert(0, str(ROOT))
    from AutoPoly.monomers.monomer_generator import AtomTypingError, SMARTSTyper
    from tools.make_gaff_reference import MOLECULES
    from tools.opls_molecules import EXTRA_MOLECULES as OPLS_EXTRA

    typer = SMARTSTyper("compass", verbose=False)
    params = CompassParameters()
    typed, untyped = [], []
    for name, smiles in dict(MOLECULES + OPLS_EXTRA + EXTRA_MOLECULES).items():
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        try:
            typer.assign_atom_types(mol)
        except AtomTypingError:
            untyped.append(name)
            continue
        missing = params.missing(mol)
        typed.append(name)
        status = "complete" if not any(missing.values()) else ""
        print(f"{name:32s} {status}")
        for kind in ("bond", "angle", "dihedral"):
            if missing[kind]:
                print(f"    no {kind}: " + ", ".join("-".join(s) for s in sorted(missing[kind])))
    print(f"\ntyped {len(typed)}, untyped {len(untyped)}: {', '.join(untyped)}")


def main():
    rules = compass_rules()
    OUT.write_text(render(rules))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rules)} rules)")
    if "--report" in sys.argv:
        report()


if __name__ == "__main__":
    main()
