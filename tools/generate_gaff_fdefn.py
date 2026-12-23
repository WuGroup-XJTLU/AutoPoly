#!/usr/bin/env python3
"""
Generate the GAFF / GAFF2 SMARTS feature-definition tables.

The rules transcribe AmberTools' antechamber atom-type definitions
(``dat/antechamber/ATOMTYPE_GFF.DEF`` and ``ATOMTYPE_GFF2.DEF``) into
RDKit SMARTS, one rule per DEF line, in DEF order.  Antechamber assigns the
*first* matching definition; AutoPoly's SMARTSTyper keeps the match with
the *highest* family priority, so rules are written with descending
priorities (first rule = highest).

Two things a per-atom SMARTS table cannot express are handled in code by
``SMARTSTyper`` (``AutoPoly/monomers/monomer_generator.py``):

* planar non-aromatic rings (antechamber AR2/AR3, e.g. quinones, maleic
  anhydride): sp2 ring carbons become ``cc`` / sp2 ring N become ``nc``;
* the paired conjugated types (cc/cd, ce/cf, cg/ch, cp/cq, nc/nd, ne/nf,
  pc/pd, pe/pf): the DEF only assigns the first member; the second is
  derived from the Kekule bond orders (single bond -> same label,
  double/triple bond -> other label), as antechamber does.

Deliberate deviation: water is typed ``ow``/``hw`` (the TIP3P-like water
types of gaff.lt/gaff2.lt) instead of antechamber's ``oh``/``ho``.

Usage (from the repository root):

    python tools/generate_gaff_fdefn.py

Validated against antechamber (AmberTools) on the benchmark set in
``tests/data/gaff_reference_types.json`` (written by
``tools/make_gaff_reference.py``; checked by tests/unit/test_gaff_typing.py,
which also checks that the committed tables equal this script's output).
"""
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "AutoPoly" / "extern" / "rdlt_data"

# ---------------------------------------------------------------------------
# SMARTS macros
# ---------------------------------------------------------------------------
# Electron-withdrawing neighbours used by antechamber for h1-h5 (N, O, F, S,
# Cl, Br, I; P is not electron-withdrawing, checked against antechamber).
EW = "[#7,#8,#9,#16,#17,#35,#53]"
# XA1: O or S with one connection (C=O, C=S, carboxylate O)
XA1 = "[#8X1,#16X1]"
# AR1 ("pure aromatic", benzene/pyridine): an atom of a six-membered ring
# whose members are all aromatic C without an exocyclic double bond, or
# pyridine-type N (2-connected, or N+ with 3 connections).
_RA = "[$([c;!$(*=*)]),$([nX2]),$([nX3+])]"
AR1 = f"$({_RA}1:{_RA}:{_RA}:{_RA}:{_RA}:{_RA}:1)"
# sp2/sp neighbours that make an atom "conjugated" (C3, C2, XB2 = N/P with
# two connections, XD3/XD4 = S/P with 3/4 connections carrying a double bond)
CONJ = "[#6X3,#6X2,#7X2,#15X2,$([#16X3,#16X4,#15X3,#15X4]=*)]"
# Amide-like N environment: N bonded to C3 that carries XA1
AMIDE = f"$(*~[#6X3]~{XA1})"
# nh-like environment: N bonded to an aromatic atom, or to C3/N2/P2 that
# carries a double bond
NH_ENV = "$(*~a),$(*~[#6X3]=*),$(*~[#7X2]=*),$(*~[#15X2]=*)"


def _h_on_c(conn: int, n_ew: int) -> str:
    """H on a carbon with `conn` connections and >= n_ew EW neighbours."""
    if n_ew == 0:
        return f"[#1;$(*~[#6X{conn}])]"
    ews = "".join(f"(~{EW})" for _ in range(n_ew - 1)) + f"~{EW}"
    return f"[#1;$(*~[#6X{conn}]{ews})]"


# ---------------------------------------------------------------------------
# Rule lists (type, SMARTS), in antechamber DEF order. `None` entries are
# GAFF2-only rules, filled in by gaff2_rules().
# ---------------------------------------------------------------------------
def gaff_rules(gaff2: bool = False):
    r = []
    add = r.append
    # ----- carbon -----
    add(("cx", "[#6X4;r3]"))
    add(("cy", "[#6X4;r4]"))
    if gaff2:
        add(("c5", "[#6X4;r5]"))
        add(("c6", "[#6X4;r6]"))
    add(("c3", "[#6X4]"))
    if gaff2:
        add(("cs", "[#6X3;$(*~[#16X1])]"))
    add(("c", f"[#6X3;$(*~{XA1})]"))
    add(("cz", "[#6X3;$(*(~[#7X3])(~[#7X3])~[#7X3])]"))
    # biaryl junction: AR1 carbon whose three neighbours are AR1 atoms, one
    # of them through a non-aromatic single bond (biphenyl, fluorene)
    add(("cp", f"[#6X3;{AR1};$(*(~[{AR1}])(~[{AR1}])-[{AR1}])]"))
    add(("ca", f"[#6X3;{AR1}]"))
    add(("cc", "[#6X3;a]"))
    add(("ce", f"[#6X3;$(*=*);$(*-{CONJ})]"))
    add(("cu", "[#6X3;r3]"))
    add(("cv", "[#6X3;r4]"))
    add(("c2", "[#6X3]"))
    add(("cg", "[#6X2;$(*#*);$(*-[#6X2,#6X3,#7X1,#7X2,#15X2])]"))
    add(("c1", "[#6X2,#6X1]"))
    # ----- hydrogen -----
    add(("hn", "[#1;$(*~[#7])]"))
    # deliberate deviation: water keeps the gaff.lt water types
    add(("hw", "[#1;$(*~[#8X2H2])]"))
    add(("ho", "[#1;$(*~[#8])]"))
    add(("hs", "[#1;$(*~[#16])]"))
    add(("hp", "[#1;$(*~[#15])]"))
    add(("hx", "[#1;$(*~[#6]~[#7X4])]"))
    add(("h3", _h_on_c(4, 3)))
    add(("h2", _h_on_c(4, 2)))
    add(("h1", _h_on_c(4, 1)))
    add(("hc", _h_on_c(4, 0)))
    add(("h5", _h_on_c(3, 2)))
    add(("h4", _h_on_c(3, 1)))
    add(("ha", "[#1]"))
    # ----- halogens -----
    add(("f", "[#9]"))
    add(("cl", "[#17]"))
    add(("br", "[#35]"))
    add(("i", "[#53]"))
    # ----- phosphorus -----
    add(("pc", "[#15X2;a]"))
    add(("pe", f"[#15X2;$(*=*);$(*-[#6X3,#6X2,#8X1,#16X1,#7X2,#15X2,$([#16X3,#16X4,#15X3,#15X4]=*)])]"))
    add(("p2", "[#15X2,#15X1]"))
    add(("px", f"[#15X3;$(*=*);$(*-[#7X2,#15X2,#6X3,$([#16X3,#16X4,#15X3,#15X4]=*)])]"))
    add(("p4", f"[#15X3;$(*=*);$(*~{XA1})]"))
    add(("p3", "[#15X3]"))
    add(("py", f"[#15X4;$(*=*);$(*-[#7X2,#15X2,#6X3,$([#16X3,#16X4,#15X3,#15X4]=*)])]"))
    add(("p5", "[#15X4,#15X5,#15X6]"))
    # ----- nitrogen -----
    if gaff2:
        add(("ns", f"[#7X3;H1;{AMIDE}]"))
        add(("nt", f"[#7X3;H2;{AMIDE}]"))
    add(("ni", f"[#7X3;r3;{AMIDE}]"))
    add(("nj", f"[#7X3;r4;{AMIDE}]"))
    add(("n", f"[#7X3;{AMIDE}]"))
    add(("nk", "[#7X4;r3]"))
    add(("nl", "[#7X4;r4]"))
    if gaff2:
        add(("nx", "[#7X4;H1]"))
        add(("ny", "[#7X4;H2]"))
        add(("nz", "[#7X4;H3]"))
        add(("n+", "[#7X4;H4]"))
    add(("n4", "[#7X4]"))
    add(("no", "[#7X3;$(*(~[#8X1])~[#8X1])]"))
    add(("na", "[#7X3;a]"))
    if gaff2:
        add(("nu", f"[#7X3;H1;{NH_ENV}]"))
        add(("nv", f"[#7X3;H2;{NH_ENV}]"))
    add(("nm", f"[#7X3;r3;{NH_ENV}]"))
    add(("nn", f"[#7X3;r4;{NH_ENV}]"))
    add(("nh", f"[#7X3;{NH_ENV}]"))
    if gaff2:
        add(("np", "[#7X3;r3;H0]"))
        add(("nq", "[#7X3;r4;H0]"))
        add(("n5", "[#7X3;r3;H1]"))
        add(("n6", "[#7X3;r4;H1]"))
        add(("n7", "[#7X3;H1]"))
        add(("n8", "[#7X3;H2]"))
        add(("n9", "[#7X3;H3]"))
    else:
        add(("np", "[#7X3;r3]"))
        add(("nq", "[#7X3;r4]"))
    add(("n3", "[#7X3]"))
    add(("nb", f"[#7X2;{AR1}]"))
    add(("nc", "[#7X2;a]"))
    add(("ne", f"[#7X2;$(*=*);$(*-[#6X3,#6X2,#8X1,#16X1,#7X2,#15X2,$([#16X3,#16X4,#15X3,#15X4]=*)])]"))
    add(("n1", "[#7X2;$(*(=*)=*),$(*#*)]"))
    add(("n2", "[#7X2]"))
    add(("n1", "[#7X1]"))
    # ----- oxygen -----
    add(("o", "[#8X1]"))
    # deliberate deviation: water keeps the gaff.lt water types
    add(("ow", "[#8X2H2]"))
    add(("oh", "[#8;X2,X3;!H0]"))
    add(("op", "[#8X2;r3]"))
    add(("oq", "[#8X2;r4]"))
    add(("os", "[#8]"))
    # ----- sulfur -----
    add(("s", "[#16X1]"))
    add(("s2", "[#16X2;$(*=*),$(*#*)]"))
    add(("sh", "[#16X2;!H0]"))
    add(("sp", "[#16X2;r3]"))
    add(("sq", "[#16X2;r4]"))
    add(("ss", "[#16X2]"))
    add(("sx", f"[#16X3;$(*=*);$(*-[#7X2,#15X2,#6X3,$([#16X3,#16X4,#15X3,#15X4]=*)])]"))
    add(("s4", "[#16X3]"))
    add(("sy", f"[#16X4;$(*=*);$(*-[#7X2,#15X2,#6X3,$([#16X3,#16X4,#15X3,#15X4]=*)])]"))
    add(("s6", "[#16X4,#16X5,#16X6]"))
    return r


HEADER = """\
# {title} SMARTS atom-type table for AutoPoly's SMARTSTyper.
#
# GENERATED by tools/generate_gaff_fdefn.py -- do not edit by hand.
# Transcribes AmberTools antechamber {deffile} (first match wins) into
# RDKit SMARTS; priorities descend so the first rule has the highest
# Family number.  Paired conjugated types (cd, cf, ch, cq, nd, nf, pd, pf)
# and planar non-aromatic rings are resolved in SMARTSTyper (post-pass).
# Atoms no rule matches (e.g. Si, B, metals) have no {title} type and make
# typing fail with an AtomTypingError.
"""


def render(rules, title, deffile):
    n = len(rules)
    lines = [HEADER.format(title=title, deffile=deffile)]
    for k, (t, smarts) in enumerate(rules):
        prio = 1000 + (n - k)  # descending: first rule wins
        lines.append(
            f"DefineFeature @atom:{t} {smarts}\n"
            f"Family {prio}{t}\n"
            "EndFeature\n"
        )
    return "\n".join(lines)


def main():
    (OUT_DIR / "gaff_lt.fdefn").write_text(
        render(gaff_rules(False), "GAFF", "ATOMTYPE_GFF.DEF"))
    (OUT_DIR / "gaff2_lt.fdefn").write_text(
        render(gaff_rules(True), "GAFF2", "ATOMTYPE_GFF2.DEF"))
    print(f"wrote {OUT_DIR / 'gaff_lt.fdefn'} and gaff2_lt.fdefn")


if __name__ == "__main__":
    main()
