#!/usr/bin/env python3
"""
Generate the DREIDING SMARTS feature-definition table (dreiding_lt.fdefn).

Atom types are the explicit-hydrogen types of the bundled ``dreiding.lt``
(Matthew Bone's moltemplate conversion of DREIDING; Mayo, Olafson, Goddard,
J. Phys. Chem. 1990, 94, 8897).  AutoPoly always builds molecules with
explicit hydrogens, so the united-atom types of that file (C_34, C_33, C_32,
C_31, C_R1, C_R1_b1), whose masses and LJ parameters include implicit
hydrogens, are never used.

Type names in ``dreiding.lt`` (deduced from its bond/dihedral coefficients):

* ``X_n``: element and hybridisation (``_3`` sp3, ``_2`` sp2, ``_1`` sp,
  ``_R`` sp2 in resonance/aromatic).
* ``_dN`` (N only): N = number of bonds - 1 for N_R/N_2 (pyridine N is
  N_R_d1, pyrrole/amide N is N_R_d2, imine N is N_2_d1, nitro N is N_2_d2).
* ``_hd`` / ``_ha``: hydrogen-bond donor (an N/O carrying an H_HB) and
  acceptor-only (an N/O with a lone pair and no H).  ``dreiding.lt`` puts
  hbond/dreiding/lj terms on donor-donor and donor-acceptor pairs.
* ``_b1`` / ``_b2``: bond-order pairing for conjugated sp2/sp atoms, which
  a per-atom SMARTS table cannot express.  ``SMARTSTyper`` adds them after
  matching (``dreiding_postprocess`` in ``AutoPoly/monomers/monomer_generator.py``),
  so this table only emits the base types.

Conventions:

* Rules are tried in order and the *first* match wins (written with
  descending family priorities, as for the OPLS/GAFF tables).
* Amide, imide, urea and carbamate N are N_R (planar, in resonance with the
  carbonyl, as in the DREIDING paper); the carbonyl C stays C_2 so that the
  C=O bond gets the double-bond force constant.  Ester and acid single-bonded
  O are O_3 (``dreiding.lt`` has the O_3-C_2 torsion for them).
* Organic F is plain F (not the acceptor F_ha): C-F is a very weak
  acceptor and DREIDING's 4 kcal/mol H-bond term would overbind it.
* Rules marked ``ANALOG``: DREIDING has a single sulfur type (S_3, 92.1
  degree angles, 1.59 A S=O bonds).  It is used for sulfoxides, sulfones
  and thiophene, so their S geometry is only approximate.
* Chemistry with no DREIDING type in ``dreiding.lt`` (ions and other
  charged groups except nitro, thiocarbonyls, phosphorus, boron, metals,
  aromatic C=O as in 2-pyridone, ...) has no rule, so typing stops with an
  error instead of producing wrong parameters.

Usage (from the repository root):

    python tools/generate_dreiding_fdefn.py

This writes ``dreiding_lt.fdefn`` and ``dreiding_lt_dict.pkl`` (zero
charge for every type the typer can emit; DREIDING charges come from the
stage-2 charge method, Gasteiger by default).
``tests/unit/test_dreiding_typing.py`` checks that the committed files equal
this script's output, that every type exists in ``dreiding.lt`` with the
right element, and the types of a set of reference molecules.
"""
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "AutoPoly" / "extern" / "rdlt_data" / "dreiding_lt.fdefn"
OUT_PKL = ROOT / "AutoPoly" / "extern" / "rdlt_data" / "dreiding_lt_dict.pkl"

# ---------------------------------------------------------------------------
# SMARTS macros
# ---------------------------------------------------------------------------
# Nitro N, neutral or charge-separated form.
NITRO_N = "[$([NX3+](=[OX1])[OX1-]),$([NX3+0](=[OX1])=[OX1])]"
# Trivalent N bonded to a carbonyl C: amide, imide, urea, carbamate.
AMIDE_N = "[NX3;+0;$(*[CX3]=[OX1])]"


def r(t, smarts, note="", analog=False):
    """One rule: DREIDING type, SMARTS (typed atom first), note."""
    return (t, smarts, note, analog)


def dreiding_rules():
    R = []
    # ------------------------------------------------------------------
    # Hydrogen
    # ------------------------------------------------------------------
    R += [
        r("H_HB", "[#1;$(*[#7,#8])]", "H on N or O (hydrogen-bond H)"),
        r("H", "[#1]", "H on C, Si, S, ..."),
    ]
    # ------------------------------------------------------------------
    # Carbon
    # ------------------------------------------------------------------
    R += [
        # Aromatic C with an exocyclic double bond (2-pyridone, uracil):
        # dreiding.lt gives C_R=O_2 a single-bond constant, so no rule.
        r("C_R", "[c;!$(*=*)]", "aromatic C"),
        r("C_1", "[CX2;$(*#*),$(*(=*)=*)]", "sp C (alkyne, nitrile, allene)"),
        r("C_2", "[CX3;+0]", "sp2 C (alkene, carbonyl, imine)"),
        r("C_3", "[CX4;+0]", "sp3 C"),
    ]
    # ------------------------------------------------------------------
    # Nitrogen
    # ------------------------------------------------------------------
    R += [
        r("N_2_d2", NITRO_N, "nitro N (3-coordinate sp2)"),
        r("N_1_ha", "[NX1;+0;$(*#*)]", "nitrile N"),
        r("N_R_d1_ha", "[nX2;+0]", "aromatic N, 2-coordinate (pyridine)"),
        r("N_R_d2_hd", "[nX3;+0;!H0]", "aromatic N-H (pyrrole, imidazole)"),
        r("N_R_d2", "[nX3;+0;H0]", "aromatic N, 3-coordinate, no H"),
        r("N_R_d2_hd", f"[$({AMIDE_N});!H0]",
          "amide/imide/urea/carbamate N-H (resonance N)"),
        r("N_R_d2", f"[$({AMIDE_N});H0]",
          "amide/imide/urea/carbamate N, no H (resonance N)"),
        r("N_2_d1_hd", "[NX2;+0;!H0;$(*=*)]", "imine N-H"),
        r("N_2_d1_ha", "[NX2;+0;$(*=*)]", "imine/azo N"),
        r("N_3_hd", "[NX3;+0;!H0]", "amine N-H (incl. aniline)"),
        r("N_3_ha", "[NX3;+0]", "tertiary amine N"),
    ]
    # ------------------------------------------------------------------
    # Oxygen
    # ------------------------------------------------------------------
    R += [
        r("O_2_ha", f"[OX1;$(*~{NITRO_N})]", "nitro O"),
        r("O_2_ha", "[OX1;+0;$(*=*)]", "double-bonded O (C=O, S=O, N=O)"),
        r("O_R_ha", "[oX2;+0]", "aromatic O (furan)"),
        r("O_3_hd", "[OX2;+0;!H0]", "O-H (water, alcohol, phenol, acid, silanol)"),
        r("O_3_ha", "[OX2;+0]", "ether/ester/siloxane O"),
    ]
    # ------------------------------------------------------------------
    # Sulfur, silicon, halogens
    # ------------------------------------------------------------------
    R += [
        r("S_3", "[SX4;+0;$(*(=[OX1])=[OX1])]", "sulfone/sulfonyl S", True),
        r("S_3", "[SX3;+0;$(*=[OX1])]", "sulfoxide S", True),
        r("S_3", "[sX2;+0]", "aromatic S (thiophene)", True),
        r("S_3", "[SX2;+0]", "thioether/thiol/disulfide S"),
        r("Si_3", "[SiX4;+0]", "sp3 Si"),
        r("F", "[FX1;+0]", "organic F (not an H-bond acceptor here)"),
        r("Cl", "[ClX1;+0]", "organic Cl"),
        r("Br", "[BrX1;+0]", "organic Br"),
        r("I", "[IX1;+0]", "organic I"),
    ]
    return R


HEADER = """\
# DREIDING atom-typing rules for RDKit (AutoPoly SMARTSTyper)
#
# GENERATED by tools/generate_dreiding_fdefn.py -- do not edit by hand.
#
# Types are the explicit-hydrogen @atom types of dreiding.lt (Mayo,
# Olafson, Goddard, J. Phys. Chem. 1990, 94, 8897).  Rules are tried in
# order; the first match wins (higher Family number = earlier rule).  The
# _b1/_b2 bond-order variants of conjugated sp2/sp atoms are added after
# matching by dreiding_postprocess (AutoPoly/monomers/monomer_generator.py).
# Rules marked ANALOG use DREIDING's only sulfur type (S_3) for S(IV)/S(VI)
# and thiophene.  Charges come from the stage-2 charge method.
"""


def render(rules):
    n = len(rules)
    lines = [HEADER]
    for k, (t, smarts, note, analog) in enumerate(rules):
        prio = 1000 + (n - k)  # descending: first rule wins
        tag = "ANALOG: " if analog else ""
        lines.append(
            f"# {tag}{note}\n"
            f"DefineFeature @atom:{t} [$({smarts})]\n"
            f"Family {prio}DREIDING\n"
            "EndFeature\n"
        )
    return "\n".join(lines)


def bond_order_variants(base):
    """Names of the _b1/_b2 variants of a base type (may not all exist)."""
    parts = base.split("_")
    if len(parts) < 2 or parts[1] not in ("2", "1", "R"):
        return []
    return ["_".join(parts[:2] + [b] + parts[2:]) for b in ("b1", "b2")]


def emitted_types(rules, defined):
    """
    Every type the typer can emit: the table's base types plus their
    _b1/_b2 variants that ``dreiding.lt`` defines (``defined``: its Masses).
    """
    types = []
    for t, *_ in rules:
        for name in [t] + bond_order_variants(t):
            if name in defined and name not in types:
                types.append(name)
    return types


def lt_masses(path=None):
    """{type: mass} from the Masses section of the bundled dreiding.lt."""
    path = path or (ROOT / "AutoPoly" / "extern" / "moltemplate"
                    / "force_fields" / "dreiding.lt")
    masses, inside = {}, False
    for line in Path(path).read_text().splitlines():
        if 'write_once("Data Masses")' in line:
            inside = True
            continue
        if inside:
            if line.strip().startswith("}"):
                break
            parts = line.split()
            if parts and parts[0].startswith("@atom:"):
                masses[parts[0][len("@atom:"):]] = float(parts[1])
    return masses


def charge_dict(rules, defined):
    """Zero charge for every emitted type (charges come from stage 2)."""
    return {f"@atom:{t}": 0.0 for t in emitted_types(rules, defined)}


def main():
    rules = dreiding_rules()
    OUT.write_text(render(rules))
    charges = charge_dict(rules, lt_masses())
    with open(OUT_PKL, "wb") as f:
        pickle.dump(charges, f, protocol=4)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rules)} rules) and "
          f"{OUT_PKL.relative_to(ROOT)} ({len(charges)} types)")


if __name__ == "__main__":
    main()
