#!/usr/bin/env python3
"""
Generate the OPLS-AA and L-OPLS SMARTS tables and charge dictionaries.

Writes ``opls_lt_2024.fdefn`` / ``opls_lt_2024_dict.pkl`` (OPLS-AA) and
``lopls_lt.fdefn`` / ``lopls_lt_dict.pkl`` (L-OPLS) in
``AutoPoly/extern/rdlt_data``.

Atom types are the type numbers of the bundled ``oplsaa.lt`` (moltemplate's
conversion of the OPLS-AA parameter file of Jorgensen et al., J. Phys.
Chem. B 2024, supporting information).  Each rule below picks the type whose
description in that file (the "In Charges" section) matches the chemical
environment.  OPLS-AA charges are assigned per type and are designed so that
the groups described in the file are neutral: with the right types a
molecule built from those groups has zero net charge.  The tests use this as
a consistency check (``tests/unit/test_opls_typing.py``).

Conventions:

* Rules are tried in order and the *first* match wins (written with
  descending family priorities, as for the GAFF tables).
* Hydrocarbon fragments use the OPLS/2020 alkane and alkylbenzene types
  (54-64; Ghahremanpour, Tirado-Rives, Jorgensen, J. Phys. Chem. B 2022,
  126, 5896) instead of the 1996 types 135-140/148-149; their charges are
  the same.  Hydrogens on sp3 carbons use type 60 unless the file defines a
  specific type for that environment (methanol, ether/ester alpha H,
  amines, halides, ...).
* Rules marked ``ANALOG`` type chemistry the file has no type for with the
  closest type (for example carbamates with the ester carbonyl types,
  siloxane O with the silyl ether O).  Their charges are not group-neutral
  in general; stage 2 neutralises every molecule/monomer (see
  ``AutoPoly/pipeline/typing.py``).
* Chemistry with neither a type nor a sensible analog (phosphorus
  compounds, imines, azo compounds, hydrazines, sulfates, ...) has no rule,
  so typing stops with an error instead of producing wrong parameters.

L-OPLS (``lopls_rules``) is OPLS-AA with the L-OPLS types of the bundled
``loplsaa.lt`` (Sui, Pluhackova, Boeckmann, JCTC 2012, 8, 1459; Pluhackova
et al., JPCB 2015, 119, 15287) where they apply: CH3/CH2 of acyclic alkane
segments (54L/57L, H 60LCH3/60LCH2), isolated acyclic C=C (141L-143L, H on
=CH- 144L), alcohols, diols, triols (154L/155L, 169L-172L) and esters
(465L-467L).  The L-OPLS groups have the same net charges as the OPLS-AA
ones, so mixing them keeps molecules neutral.  The L-OPLS charges are taken
from the papers (``L_OPLS_CHARGES``) because the "In Charges" section of
loplsaa.lt lists the diol O under 227L and the uracil C6 under 381L.

Usage (from the repository root):

    python tools/generate_opls_fdefn.py

``tests/unit/test_opls_typing.py`` checks that the committed table equals
this script's output, that every type exists in ``oplsaa.lt`` with the
right element, the reference molecules (``tests/data/opls_reference_types.json``),
and net charges.
"""
import pickle
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "AutoPoly" / "extern" / "rdlt_data"
OUT = DATA / "opls_lt_2024.fdefn"
LOPLS_OUT = DATA / "lopls_lt.fdefn"
OPLSAA_LT = ROOT / "AutoPoly" / "extern" / "moltemplate" / "force_fields" / "oplsaa.lt"

# ---------------------------------------------------------------------------
# SMARTS macros
# ---------------------------------------------------------------------------
CO = "[#6X3]=[OX1]"                       # carbonyl group (C first)
NITRO = "[$([NX3+](=[OX1])[OX1-]),$([NX3](=[OX1])=[OX1])]"
# Amine N: trivalent N that is not part of an amide/imide/urea/carbamate,
# sulfonamide, nitro group, amidine, N-N or N-O bond.  Aryl amines
# (anilines) are amines in OPLS-AA (types 900-918).
AMINE_N = ("[NX3;!$(N[#6X3]=[OX1,SX1,NX2]);!$(N[SX4](=O)=O);"
           "!$(N~[OX1]);!$(N[#7,#8])]")
# Ether O: two-connected O bonded to two C/Si atoms, not an ester, acid,
# carbonate or anhydride O (no carbonyl neighbour).
ARYL = "[c;!$(c=[OX1])]"         # aromatic C, not an aromatic-perceived C=O
ETHER_O = "[OX2;!$(O[CX3]=[OX1]);$(O([#6,Si])[#6,Si])]"
HYDROCARBON = "!$(*~[!#6;!#1])"          # only C/H neighbours
# L-OPLS environments: acyclic carbons whose neighbours and next neighbours
# are only H and sp3 carbons (alkane segments; carbons next to a functional
# group keep the OPLS-AA types, some of which are specific, e.g. the CH3 of
# propylene carbonate), and acyclic C=C carbons whose other neighbours are
# only H and sp3 carbons (isolated alkenes).
ALKANE_SEG = ("!R;!$(*~[!#6;!#1]);!$(*~[#6;!X4]);"
              "!$(*~[#6]~[!#6;!#1]);!$(*~[#6]~[#6;!X4])")
ISO_ALKENE = "!R;!$(*~[!#6;!#1]);!$(*-[#6;!X4])"


def r(t, smarts, note="", analog=False):
    """One rule: OPLS type number, SMARTS (typed atom first), note."""
    return (str(t), smarts, note, analog)


def opls_rules():
    R = []
    # ------------------------------------------------------------------
    # Ions
    # ------------------------------------------------------------------
    R += [
        r(400, "[F-]", "F-"), r(401, "[Cl-]", "Cl-"), r(402, "[Br-]", "Br-"),
        r(403, "[I-]", "I-"), r(406, "[Li+]", "Li+"), r(407, "[Na+]", "Na+"),
        r(408, "[K+]", "K+"), r(409, "[Rb+]", "Rb+"), r(410, "[Cs+]", "Cs+"),
        r(411, "[Mg+2]", "Mg++"), r(412, "[Ca+2]", "Ca++"),
        r(413, "[Sr+2]", "Sr++"), r(414, "[Ba+2]", "Ba++"),
    ]
    # ------------------------------------------------------------------
    # Hydrogen
    # ------------------------------------------------------------------
    R += [
        # on O
        r(9998, "[#1][OX2H2]", "TIP3P water H"),
        r(270, f"[#1][OX2][#6X3]=[OX1]", "H in carboxylic acid"),
        r(168, "[#1][OX2]c", "H phenol"),
        r(1074, "[#1][OX2][Si]", "H in SiOH silanol"),
        r(188, "[#1][OX2][CX4][OX2][#6]", "H(O) hemiacetal"),
        r(172, "[#1][OX2][CX4]([CX4][OX2H1])[CX4][OX2H1]", "H(O) triols"),
        r(172, "[#1][OX2][CX4][CX4]([OX2H1])[CX4][OX2H1]", "H(O) triols"),
        r(170, "[#1][OX2][CX4][CX4][OX2H1]", "H(O) diols"),
        r(155, "[#1][OX2][CX4]", "H(O) mono alcohols"),
        # on N
        r(289, "[#1][NX4H4+]", "H (NH4+)"),
        r(290, "[#1][NX4H3+]", "H (RNH3+)"),
        r(310, "[#1][NX4H2+]", "H (R2NH2+)"),
        r(941, "[#1][NX4H1+]", "H (R3NH+)"),
        r(128, "[#1][NX3H3]", "H ammonia"),
        r(250, "[#1][#7X3H2][#6X3](=[OX1])[#7X3H2]", "H in urea"),
        r(254, "[#1][#7X3]([#6X3]=[OX1])[#6X3]=[OX1]", "H(N) in imide"),
        r(479, "[#1][#7X3H2][SX4](=[OX1])=[OX1]", "H on N: primary sulfonamide"),
        r(481, "[#1][#7X3H1][SX4](=[OX1])=[OX1]", "H on N: secondary sulfonamide"),
        r(240, f"[#1][#7X3H2]{CO}", "H on N: primary amide"),
        r(241, f"[#1][#7X3H1]{CO}", "H on N: secondary amide (also urethane/urea NH)"),
        r(562, "[#1][nX3;$(n1:c:[nX2]:c:c:1)]", "H1 in imidazole"),
        r(545, "[#1][nX3]", "H1 in pyrrole"),
        r(909, f"[#1][NX3H2;{AMINE_N[1:-1]}]", "H(N) primary amines"),
        r(910, f"[#1][NX3H1;{AMINE_N[1:-1]}]", "H(N) secondary amines"),
        # on S, Si
        r(205, "[#1][SX2H2]", "H in H2S"),
        r(204, "[#1][SX2]", "H(S) thiols"),
        r(1064, "[#1][Si]", "H on Si"),
        # on sp/sp2 C
        r(926, "[#1][CX2]#[CX2]", "alkyne terminal H"),
        r(1045, "[#1][#6X3](=[OX1])[#7X3H0]", "H on CO: tert formamide"),
        r(279, "[#1][#6X3]=[OX1]", "H in aldehyde & formamide"),
        r(524, "[#1][c;$(c1:n:c:c:c:c:1)]", "H1 in pyridine"),
        r(525, "[#1][c;$(c1:c:n:c:c:c:1)]", "H2 in pyridine"),
        r(526, "[#1][c;$(c1:c:c:n:c:c:1)]", "H3 in pyridine"),
        r(529, "[#1][c;$(c1:n:c:c:n:c:1)]", "H in pyrazine"),
        r(534, "[#1][c;$(c1:n:c:c:c:n:1)]", "H2 in pyrimidine"),
        r(535, "[#1][c;$(c1:n:c:n:c:c:1)]", "H4 in pyrimidine"),
        r(536, "[#1][c;$(c1:c:n:c:n:c:1)]", "H5 in pyrimidine"),
        r(540, "[#1][c;$(c1:n:n:c:c:c:1)]", "H3 in pyridazine"),
        r(541, "[#1][c;$(c1:c:n:n:c:c:1)]", "H4 in pyridazine"),
        r(643, "[#1][c;$(c1:n:c:n:c:n:1)]", "H in 1,3,5-triazine"),
        r(663, "[#1][c;$(c1:[nX2]:c:c:[nX3;$(n[CX4])]:1)]", "H2 in 1-methylimidazole"),
        r(664, "[#1][c;$(c1:c:[nX3;$(n[CX4])]:c:[nX2]:1)]", "H4 in 1-methylimidazole"),
        r(665, "[#1][c;$(c1:c:[nX2]:c:[nX3;$(n[CX4])]:1)]", "H5 in 1-methylimidazole"),
        r(563, "[#1][c;$(c1:[nX2]:c:c:[nX3]:1)]", "H2 in imidazole"),
        r(564, "[#1][c;$(c1:c:[nX3]:c:[nX2]:1)]", "H4 in imidazole"),
        r(565, "[#1][c;$(c1:c:[nX2]:c:[nX3]:1)]", "H5 in imidazole"),
        r(546, "[#1][c;$(c1:[nX3]:c:c:c:1)]", "H2 in pyrrole"),
        r(547, "[#1][c;$(c1:c:[nX3]:c:c:1)]", "H3 in pyrrole"),
        r(576, "[#1][c;$(c1:o:c:c:n:1)]", "H2 in oxazole"),
        r(577, "[#1][c;$(c1:n:c:o:c:1)]", "H4 in oxazole"),
        r(578, "[#1][c;$(c1:o:c:n:c:1)]", "H5 in oxazole"),
        r(569, "[#1][c;$(c1:o:c:c:c:1)]", "H2 in furan"),
        r(570, "[#1][c;$(c1:c:o:c:c:1)]", "H3 in furan"),
        r(569, "[#1][c;$(c1:s:c:c:c:1)]", "H2 in thiophene (furan H2)", analog=True),
        r(570, "[#1][c;$(c1:c:s:c:c:1)]", "H3 in thiophene (furan H3)", analog=True),
        r(146, "[#1]c", "benzene H"),
        r(144, "[#1][CX3]=[CX3]", "alkene H"),
        # on sp3 C
        r(60, "[#1][CX4H4]", "H all-atom H: alkanes (methane, OPLS/2020)"),
        r(156, "[#1][CX4H3][OX2H1]", "H(C) methanol"),
        r(192, "[#1][CX4H2]([OX2H1])[OX2][#6]", "H hemiacetal OCH2OH"),
        r(196, "[#1][CX4H1]([OX2H1])[OX2][#6]", "H hemiacetal OCHROH"),
        r(190, f"[#1][CX4H2]({ETHER_O})[OX2][#6]", "H acetal OCH2O"),
        r(194, f"[#1][CX4H1]({ETHER_O})[OX2][#6]", "H acetal OCHRO"),
        r(1029, "[#1][CX4]1[OX2][CX4]1", "H epoxide on C-O"),
        r(176, "[#1][CX4]([OX2H1])[CX4][OX2H1]", "H(CXOH) diols, triols"),
        r(778, "[#1][CX4H1][OX2][#6X3](=[OX1])[OX2]", "H in CH, carbonate"),
        r(777, "[#1][CX4][OX2][#6X3](=[OX1])[OX2]", "H in CH2/CH3, carbonate"),
        r(779, "[#1][CX4H3][CX4H1][OX2][#6X3](=[OX1])[OX2]", "H in CH3, propylene carbonate"),
        r(469, f"[#1][CX4][OX2]{CO}", "alkoxy H's in esters"),
        r(794, f"[#1][CX4H3]{ETHER_O}", "alpha H ether (CH3-O-R, OPLS/2020)"),
        r(185, f"[#1][CX4]{ETHER_O}", "alpha H ether (OPLS/2020)"),
        r(1124, "[#1][CX4][NX4H0+]", "H in CH3NR3+"),
        r(60, f"[#1][CX4][#7X3H0]({ARYL})[#6X3]=[OX1]", "H on N-alkyl of N-aryl tertiary amide"),
        r(1042, f"[#1][CX4][#7X3H0]([#6])[#6X3]=[OX1]", "H on CT: tertiary amide"),
        r(666, "[#1][CX4H3][nX3;$(n1:c:[nX2]:c:c:1)]", "HC1 in 1-methylimidazole"),
        r(483, "[#1][CX4H3][#7X3][SX4](=[OX1])=[OX1]", "H of alpha CH3-N sulfonamide"),
        r(485, "[#1][CX4H2][#7X3][SX4](=[OX1])=[OX1]", "H of alpha CH2-N sulfonamide"),
        r(477, "[#1][CX4][SX4](=[OX1])(=[OX1])[#7X3]", "H of Me on S of sulfonamide"),
        r(911, f"[#1][CX4]{AMINE_N}", "H(C) on C bonded to amine N"),
        r(911, "[#1][CX4][nX3]", "H(C) on C bonded to aromatic N", analog=True),
        r(763, f"[#1][CX4]{NITRO}", "alpha-H in nitroalkanes"),
        r(967, "[#1][CX4](F)F", "H in CF2H"),
        r(958, "[#1][CX4]F", "H in RCHF"),
        r(153, "[#1][CX4]Cl", "H in RCH2Cl"),
        r(977, "[#1][CX4]Br", "H in RCHBr"),
        r(1015, "[#1][CX4]I", "H in RCHI"),
        r(282, "[#1][CX4][#6X3](=[OX1])[#6,#1,F,Cl,Br,I]",
          "H on C-alpha in ketone, aldehyde, acyl halide"),
        r(282, "[#1][CX4][#6X3](=[OX1])[OX2H0]",
          "H on C-alpha of esters (ester R on C=O uses ketone params 280-282)"),
        r(759, "[#1][CX4][CX2]#[NX1]", "alpha-H in nitriles"),
        r(60, "[#1][CX4]", "H all-atom H: alkanes (OPLS/2020)"),
    ]
    # ------------------------------------------------------------------
    # sp3 carbon
    # ------------------------------------------------------------------
    R += [
        r(138, "[CX4H4]", "CH4 methane (OPLS/2020)"),
        # fluorinated
        r(964, "[CX4](F)(F)(F)F", "CF4"),
        r(725, "[CX4](F)(F)(F)c", "CF3 trifluoromethylbenzene"),
        r(966, "[CX4H1](F)(F)", "CF2H"),
        r(961, "[CX4](F)(F)(F)[#6]", "CF3 perfluoroalkanes"),
        r(962, "[CX4H0](F)(F)([#6])[#6]", "CF2 perfluoroalkanes"),
        r(963, "[CX4H0](F)([#6](F))([#6](F))[#6](F)", "CF perfluoroalkanes"),
        r(960, "[CX4H0](F)", "R3CF"),
        r(959, "[CX4H1](F)", "R2CHF"),
        r(957, "[CX4H2](F)", "RCH2F"),
        r(957, "[CX4H3](F)", "CH3F", analog=True),
        # chlorinated, brominated, iodinated
        r(122, "[CX4](Cl)(Cl)(Cl)Cl", "C CCl4"),
        r(152, "[CX4H2](Cl)Cl", "CH2Cl2", analog=True),
        r(973, "[CX4H1](Cl)(Cl)Cl", "CHCl3", analog=True),
        r(152, "[CX4H3](Cl)", "CH3Cl", analog=True),
        r(152, "[CX4H2](Cl)", "RCH2Cl"),
        r(973, "[CX4H1](Cl)", "R2CHCl"),
        r(974, "[CX4H0](Cl)", "R3CCl"),
        r(976, "[CX4H3](Br)", "CH3Br", analog=True),
        r(976, "[CX4H2](Br)", "RCH2Br"),
        r(978, "[CX4H1](Br)", "R2CHBr"),
        r(979, "[CX4H0](Br)", "R3CBr"),
        r(1011, "[CX4H3](I)", "CH3I", analog=True),
        r(1011, "[CX4H2](I)", "C(I) primary iodoalkane"),
        r(1012, "[CX4H1](I)", "C(I) secondary iodoalkane"),
        r(1013, "[CX4H0](I)", "C(I) tertiary iodoalkane"),
        # nitro, nitrile, alkyne neighbours
        r(762, f"[CX4H3]{NITRO}", "CT-NO2 nitromethane"),
        r(764, f"[CX4H2]{NITRO}", "CT-NO2 nitroethane"),
        r(765, f"[CX4H1]{NITRO}", "CT-NO2 2-nitropropane"),
        r(766, f"[CX4H0]{NITRO}", "CT-NO2 2-methyl-2-nitropropane"),
        r(769, "[CX4H2](c)[CX2]#[NX1]", "CH2 in PhCH2CN"),
        r(755, "[CX4H3][CX2]#[NX1]", "CH3 in CH3CN"),
        r(756, "[CX4H2][CX2]#[NX1]", "CH2 in RCH2CN"),
        r(757, "[CX4H1][CX2]#[NX1]", "CH in R2CHCN"),
        r(758, "[CX4H0][CX2]#[NX1]", "C in R3CCN"),
        r(927, "[CX4H3][CX2]#[CX2]", "H3C-C#C"),
        r(928, "[CX4H2][CX2]#[CX2]", "RCH2-C#C"),
        r(929, "[CX4H1][CX2]#[CX2]", "R2CH-C#C"),
        r(930, "[CX4H0][CX2]#[CX2]", "R3C-C#C"),
        # ammonium neighbours
        r(1120, "[CX4H3][NX4H0+]", "C in CH3NR3+"),
        r(1121, "[CX4H2][NX4H0+]", "C in RCH2NR3+"),
        r(1122, "[CX4H1][NX4H0+]", "C in R2CHNR3+"),
        r(1123, "[CX4H0][NX4H0+]", "C in R3CNR3+"),
        r(942, "[CX4H3][NX4H1+]", "C in CH3NHR2+"),
        r(943, "[CX4H2][NX4H1+]", "C in RCH2NHR2+"),
        r(944, "[CX4H1][NX4H1+]", "C in R2CHNHR2+"),
        r(945, "[CX4H0][NX4H1+]", "C in R3CNHR2+"),
        r(297, "[CX4H3][NX4H2+]", "CT in CH3NH2+R"),
        r(291, "[CX4H3][NX4H3+]", "C in CH3NH3+"),
        r(292, "[CX4H2][NX4H3+]", "C in RCH2NH3+"),
        r(293, "[CX4H1][NX4H3+]", "C in R2CHNH3+"),
        r(294, "[CX4H0][NX4H3+]", "C in R3CNH3+"),
        # amine neighbours (benzylic first)
        r(919, "[CX4H2](c)[#7X3H2]", "C in CH2NH2 benzyl amines"),
        r(920, "[CX4H1](c)[#7X3H2]", "C in CHRNH2 benzyl amines"),
        r(921, "[CX4H0](c)[#7X3H2]", "C in CR2NH2 benzyl amines"),
        r(924, f"[CX4H2](c)[NX3H1;{AMINE_N[1:-1]}]", "C in CH2NHR benzyl amines"),
        r(989, f"[CX4H2](c)[NX3H0;{AMINE_N[1:-1]}]", "C in CH2NR2 benzyl amines"),
        r(903, f"[CX4H3][NX3H2;{AMINE_N[1:-1]}]", "CH3(N) primary amines"),
        r(904, f"[CX4H3][NX3H1;{AMINE_N[1:-1]}]", "CH3(N) secondary amines"),
        r(905, f"[CX4H3][NX3H0;{AMINE_N[1:-1]}]", "CH3(N) tertiary amines"),
        r(906, f"[CX4H2][NX3H2;{AMINE_N[1:-1]}]", "CH2(N) primary amines"),
        r(907, f"[CX4H2][NX3H1;{AMINE_N[1:-1]}]", "CH2(N) secondary amines"),
        r(908, f"[CX4H2][NX3H0;{AMINE_N[1:-1]}]", "CH2(N) tertiary amines"),
        r(912, f"[CX4H1][NX3H2;{AMINE_N[1:-1]}]", "CH primary isopropyl amine"),
        r(914, f"[CX4H1][NX3H1;{AMINE_N[1:-1]}]", "CH secondary isopropyl amine"),
        r(915, f"[CX4H1][NX3H0;{AMINE_N[1:-1]}]", "CH tertiary isopropyl amine"),
        r(913, f"[CX4H0][NX3H2;{AMINE_N[1:-1]}]", "C primary t-butyl amine"),
        r(913, f"[CX4H0]{AMINE_N}", "C secondary/tertiary t-butyl amine",
          analog=True),
        # sulfonamide
        r(476, "[CX4][SX4](=[OX1])(=[OX1])[#7X3]", "CH3 attached to S of sulfonamide"),
        r(482, "[CX4H3][#7X3][SX4](=[OX1])=[OX1]", "alpha CH3-N of sulfonamide"),
        r(484, "[CX4H2][#7X3][SX4](=[OX1])=[OX1]", "alpha CH2-N of sulfonamide"),
        r(486, "[CX4H3][CX4H2][#7X3][SX4](=[OX1])=[OX1]",
          "beta CH3 of N-ethyl sulfonamide"),
        # amide N-alkyl (tertiary: 2004 parameters 1035-1045)
        r(243, f"[CX4H3][#7X3H0]({ARYL})[#6X3]=[OX1]", "C on N: tertiary N-Me amide (N-aryl)"),
        r(245, f"[CX4H2][#7X3H0]({ARYL})[#6X3]=[OX1]", "C on N: tertiary N-CH2R amide (N-aryl)"),
        r(246, f"[CX4H1,CX4H0][#7X3H0]({ARYL})[#6X3]=[OX1]", "C on N: tertiary N-CHR2 amide (N-aryl)"),
        r(1038, f"[CX4H3][#7X3H0]([#6])[#6X3]=[OX1]", "C on N: tertiary amide CH3"),
        r(1039, f"[CX4H2][#7X3H0]([#6])[#6X3]=[OX1]", "C on N: tertiary amide CH2R"),
        r(1040, f"[CX4H1][#7X3H0]([#6])[#6X3]=[OX1]", "C on N: tertiary amide CHR2"),
        r(1041, f"[CX4H0][#7X3H0]([#6])[#6X3]=[OX1]", "C on N: tertiary amide CR3"),
        r(242, f"[CX4H3][#7X3H1]{CO}", "C on N: secondary N-Me amide"),
        r(244, f"[CX4H2][#7X3H1]{CO}", "C on N: secondary N-CH2R amide"),
        r(229, f"[CX4H1][#7X3H1]{CO}", "C on N: secondary N-CHR2 amide"),
        r(230, f"[CX4H0][#7X3H1]{CO}", "C on N: secondary N-CR3 amide"),
        # alkyl groups on heteroaromatic rings
        r(662, "[CX4H3][nX3;$(n1:c:[nX2]:c:c:1)]", "C1 in 1-methylimidazole"),
        r(667, "[CX4H2][nX3;$(n1:c:[nX2]:c:c:1)]", "C1 in 1-ethylimidazole"),
        r(668, "[CX4H1,CX4H0][nX3;$(n1:c:[nX2]:c:c:1)]", "C1 in 1-isopropylimidazole"),
        r(670, "[CX4H3][c;$(c1:n:c:c:c:c:1)]", "CH3, 2-methyl pyridine"),
        r(671, "[CX4H2][c;$(c1:n:c:c:c:c:1)]", "CH2, 2-ethyl pyridine"),
        r(672, "[CX4H3][c;$(c1:n:n:c:c:c:1)]", "CH3, 3-methyl pyridazine"),
        r(673, "[CX4H2][c;$(c1:n:n:c:c:c:1)]", "CH2, 3-ethyl pyridazine"),
        r(674, "[CX4H3][c;$(c1:n:c:n:c:c:1)]", "CH3, 4-methyl pyrimidine"),
        r(675, "[CX4H2][c;$(c1:n:c:n:c:c:1)]", "CH2, 4-ethyl pyrimidine"),
        r(676, "[CX4H3][c;$(c1:n:c:c:n:c:1)]", "CH3, 2-methyl pyrazine"),
        r(677, "[CX4H2][c;$(c1:n:c:c:n:c:1)]", "CH2, 2-ethyl pyrazine"),
        r(678, "[CX4H3][c;$(c1:[nX3]:c:c:c:1)]", "CH3, 2-methyl pyrrole"),
        r(679, "[CX4H2][c;$(c1:[nX3]:c:c:c:1)]", "CH2, 2-ethyl pyrrole"),
        r(680, "[CX4H3][c;$(c1:o:c:c:c:1)]", "CH3, 2-methyl furan"),
        r(681, "[CX4H2][c;$(c1:o:c:c:c:1)]", "CH2, 2-ethyl furan"),
        r(670, "[CX4H3][c;$(c1:c:n:c:c:c:1),$(c1:c:c:n:c:c:1)]",
          "CH3 on pyridine C3/C4", analog=True),
        r(671, "[CX4H2][c;$(c1:c:n:c:c:c:1),$(c1:c:c:n:c:c:1)]",
          "CH2 on pyridine C3/C4", analog=True),
        # alkyl on aromatic N (N-alkyl pyrrole/imidazole/carbazole)
        r(905, "[CX4H3][nX3]", "CH3 on aromatic N", analog=True),
        r(908, "[CX4H2][nX3]", "CH2 on aromatic N", analog=True),
        r(915, "[CX4H1][nX3]", "CH on aromatic N", analog=True),
        r(913, "[CX4H0][nX3]", "C on aromatic N", analog=True),
        # imide acyl R, carboxylate alpha C
        r(256, "[CX4H3][#6X3](=[OX1])[#7X3][#6X3]=[OX1]", "C in CH3 imide"),
        r(257, "[CX4H2][#6X3](=[OX1])[#7X3][#6X3]=[OX1]", "C in RCH2 imide"),
        r(258, "[CX4H1][#6X3](=[OX1])[#7X3][#6X3]=[OX1]", "C in R2CH imide"),
        r(259, "[CX4H0][#6X3](=[OX1])[#7X3][#6X3]=[OX1]", "C in R3C imide"),
        r(273, "[CX4H3][#6X3](=[OX1])[OX1-]", "C: CH3, carboxylate ion"),
        r(274, "[CX4H2][#6X3](=[OX1])[OX1-]", "C: CH2, carboxylate ion"),
        r(275, "[CX4H1][#6X3](=[OX1])[OX1-]", "C: CH, carboxylate ion"),
        r(276, "[CX4H0][#6X3](=[OX1])[OX1-]", "C: C, carboxylate ion"),
        # alcohols
        r(157, "[CX4H3][OX2H1]", "C: CH3 methanol"),
        r(191, "[CX4H2]([OX2H1])[OX2][#6]", "C hemiacetal OCH2OH"),
        r(195, "[CX4H1]([OX2H1])[OX2][#6]", "C hemiacetal OCHROH"),
        r(198, "[CX4H0]([OX2H1])[OX2][#6]", "C hemiacetal OCRROH"),
        r(173, "[CX4H2]([OX2H1])[CX4][OX2H1]", "C(H2OH): diols, triols"),
        r(174, "[CX4H1]([OX2H1])[CX4][OX2H1]", "C(HROH): diols, triols"),
        r(175, "[CX4H0]([OX2H1])[CX4][OX2H1]", "C(R2OH): diols, triols"),
        r(218, "[CX4H2](c)[OX2H1]", "C in CH2OH benzyl alcohols"),
        r(219, "[CX4H1](c)[OX2H1]", "C in CHROH benzyl alcohols"),
        r(220, "[CX4H0](c)[OX2H1]", "C in CR2OH benzyl alcohols"),
        r(157, "[CX4H2][OX2H1]", "C: CH2, primary alcohols"),
        r(158, "[CX4H1][OX2H1]", "C: CH, secondary alcohols"),
        r(159, "[CX4H0][OX2H1]", "C: C, tertiary alcohols (OPLS/2020)"),
        # acetals, epoxides
        r(189, f"[CX4H2]({ETHER_O})[OX2][#6]", "C(H2O2): acetal OCH2O"),
        r(193, f"[CX4H1]({ETHER_O})[OX2][#6]", "C(HCO2): acetal OCHRO"),
        r(197, f"[CX4H0]({ETHER_O})[OX2][#6]", "C(C2O2): acetal OCRRO"),
        r(1026, "[CX4H2]1[OX2][CX4]1", "CH2 epoxide"),
        r(1027, "[CX4H1]1[OX2][CX4]1", "CH epoxide"),
        r(1028, "[CX4H0]1[OX2][CX4]1", "C epoxide"),
        # carbonate, ester alkoxy C (also carbamate, anhydride)
        r(776, "[CX4H3][CX4H1][OX2][#6X3](=[OX1])[OX2]", "C in CH3, propylene carbonate"),
        r(789, "[CX4H3][OX2][#6X3](=[OX1])[OX2]", "methoxy C in carbonate"),
        r(774, "[CX4H2][OX2][#6X3](=[OX1])[OX2]", "C in CH2, carbonate"),
        r(775, "[CX4H1,CX4H0][OX2][#6X3](=[OX1])[OX2]", "C in CH, carbonate"),
        r(468, f"[CX4H3][OX2]{CO}", "methoxy C in esters"),
        r(490, f"[CX4H2][OX2]{CO}", "C(H2OS) ethyl ester"),
        r(491, f"[CX4H1][OX2]{CO}", "C(HOS) i-pr ester"),
        r(492, f"[CX4H0][OX2]{CO}", "C(OS) t-bu ester"),
        # ethers (benzylic first)
        r(922, f"[CX4H2](c){ETHER_O}", "C in CH2OR benzyl ethers"),
        r(997, f"[CX4H1](c){ETHER_O}", "C in CHROR benzyl ethers"),
        r(998, f"[CX4H0](c){ETHER_O}", "C in CRROR benzyl ethers"),
        r(181, f"[CX4H3]{ETHER_O}", "C(H3OR): methyl ether"),
        r(182, f"[CX4H2]{ETHER_O}", "C(H2OR): ethyl ether"),
        r(183, f"[CX4H1]{ETHER_O}", "C(HOR): i-Pr ether"),
        r(184, f"[CX4H0]{ETHER_O}", "C(OR): t-Bu ether"),
        # sulfur neighbours
        r(217, "[CX4H3][SX2H1]", "C: CH3, methanethiol"),
        r(206, "[CX4H2][SX2H1]", "C: CH2, thiols"),
        r(207, "[CX4H1][SX2H1]", "C: CH, thiols"),
        r(208, "[CX4H0][SX2H1]", "C: C, thiols"),
        r(213, "[CX4H3][SX2][SX2]", "C: CH3, disulfides"),
        r(214, "[CX4H2][SX2][SX2]", "C: CH2, disulfides"),
        r(215, "[CX4H1][SX2][SX2]", "C: CH, disulfides"),
        r(216, "[CX4H0][SX2][SX2]", "C: C, disulfides"),
        r(498, "[CX4H3][SX3]=[OX1]", "CH3 sulfoxide"),
        r(499, "[CX4H2][SX3]=[OX1]", "CH2 sulfoxide"),
        r(499, "[CX4H1,CX4H0][SX3]=[OX1]", "CH/C sulfoxide", analog=True),
        r(923, "[CX4H2](c)[SX2][#6]", "C in CH2SR benzyl sulfides"),
        r(213, "[CX4H3][SX2]c", "CH3 in thioanisole (C 228 + S 222 + CH3 213 = 0)"),
        r(209, "[CX4H3][SX2][#6]", "C: CH3, sulfides"),
        r(210, "[CX4H2][SX2][#6]", "C: CH2, sulfides"),
        r(211, "[CX4H1][SX2][#6]", "C: CH, sulfides"),
        r(212, "[CX4H0][SX2][#6]", "C: C, sulfides"),
        # sulfone alkyl groups are neutral alkane groups (S + 2 O sum to 0)
        r(54, "[CX4H3][SX4](=[OX1])(=[OX1])[#6]", "CH3 on sulfone (alkane)"),
        r(57, "[CX4H2][SX4](=[OX1])(=[OX1])[#6]", "CH2 on sulfone (alkane)"),
        r(58, "[CX4H1][SX4](=[OX1])(=[OX1])[#6]", "CH on sulfone (alkane)"),
        r(59, "[CX4H0][SX4](=[OX1])(=[OX1])[#6]", "C on sulfone (alkane)"),
        # silicon neighbours
        r(1065, "[CX4H3][Si]", "CH3 on Si"),
        r(1066, "[CX4H2][Si]", "CH2 on Si"),
        r(1067, "[CX4H1][Si]", "CH on Si"),
        r(1068, "[CX4H0][Si]", "C on Si"),
        # hydrocarbons: alkylbenzenes, small rings, alkanes (OPLS/2020)
        r(62, f"[CX4H2;{HYDROCARBON}](c)c", "CH2, diphenylmethane"),
        r(61, f"[CX4H3;{HYDROCARBON}]c", "CH3, toluene (OPLS/2020)"),
        r(62, f"[CX4H2;{HYDROCARBON}]c", "CH2, ethyl benzene (OPLS/2020)"),
        r(63, f"[CX4H1;{HYDROCARBON}][c;$(c1:a:a:a:a:a:1);!$(c1:c:c:c:c:c:1)]",
          "CH on heteroaromatic ring", analog=True),
        r(64, f"[CX4H0;{HYDROCARBON}][c;$(c1:a:a:a:a:a:1);!$(c1:c:c:c:c:c:1)]",
          "C on heteroaromatic ring", analog=True),
        r(63, f"[CX4H1;{HYDROCARBON}]c", "CH, i-propyl benzene (OPLS/2020)"),
        r(64, f"[CX4H0;{HYDROCARBON}]c", "C, t-butyl benzene (OPLS/2020)"),
        r(711, f"[CX4H2;{HYDROCARBON};$(C1CC1)]", "CH2 cyclopropane"),
        r(712, f"[CX4H1;{HYDROCARBON};$(C1CC1)]", "CHR cyclopropane"),
        r(713, f"[CX4H0;{HYDROCARBON};$(C1CC1)]", "CR2 cyclopropane"),
        r(714, f"[CX4H2;{HYDROCARBON};$(C1CCC1)]", "CH2 cyclobutane"),
        r(715, f"[CX4H1;{HYDROCARBON};$(C1CCC1)]", "CHR cyclobutane"),
        r(716, f"[CX4H0;{HYDROCARBON};$(C1CCC1)]", "CR2 cyclobutane"),
        r(56, f"[CX4H3;{HYDROCARBON}][CX4H0]", "neo-CH3 alkanes"),
        r(55, f"[CX4H3;{HYDROCARBON}][CX4H1]", "iso-CH3 alkanes"),
        r(54, f"[CX4H3;{HYDROCARBON}]", "n-CH3 alkanes"),
        r(57, f"[CX4H2;{HYDROCARBON}]", "CH2 alkanes"),
        r(58, f"[CX4H1;{HYDROCARBON}]", "CH alkanes"),
        r(59, f"[CX4H0;{HYDROCARBON}]", "C alkanes"),
    ]
    # ------------------------------------------------------------------
    # sp / sp2 carbon
    # ------------------------------------------------------------------
    R += [
        # carbonyl carbons
        r(772, "[#6X3](=[OX1])([OX2])[OX2]", "C=O carbonate"),
        r(247, "[#6X3](=[OX1])([#7X3])[#7X3]", "C in urea (also substituted)"),
        r(465, "[#6X3](=[OX1])([OX2])[#7X3]", "carbamate C (ester C=O types)",
          analog=True),
        r(252, "[#6X3](=[OX1])([#6;!X4])[#7X3][#6X3]=[OX1]", "C(=O) in aryl/vinyl imide", analog=True),
        r(252, "[#6X3](=[OX1])[#7X3][#6X3]=[OX1]", "C(=O) in imide"),
        r(465, "[#6X3](=[OX1])[OX2][#6X3]=[OX1]", "anhydride C", analog=True),
        r(235, f"[#6X3](=[OX1])([#6,#1])[#7X3H0]{ARYL}", "C=O in N-aryl tertiary amide (old set, with 987/988)"),
        r(1043, "[#6X3H1](=[OX1])[#7X3H0]", "C=O in tert formamide"),
        r(235, "[c](=[OX1])[#7X3]", "aromatic-perceived ring amide C (pyridone)", analog=True),
        r(234, "[#6X3](=[OX1])(c)[#7X3]", "C=O in benzamide"),
        r(1035, "[#6X3](=[OX1])([#6])[#7X3H0]", "C=O in tert amide"),
        r(235, "[#6X3](=[OX1])([#6,#1])[#7X3]", "C=O in amide"),
        r(470, "[#6X3](=[OX1])(c)[OX2H1]", "Co in benzoic acid"),
        r(267, "[#6X3](=[OX1])[OX2H1]", "Co in carboxylic acid"),
        r(271, "[#6X3](=[OX1])[OX1-]", "C in COO- carboxylate"),
        r(471, "[#6X3](=[OX1])(c)[OX2][#6]", "Co in methyl benzoate"),
        r(465, "[#6X3](=[OX1])([#6,#1])[OX2][#6,Si]", "C esters"),
        r(277, "[#6X3](=[OX1])[F,Cl,Br,I]", "C acyl halide (tentative, not group-neutral)", analog=True),
        r(232, "[#6X3H1](=[OX1])c", "C=O in benzaldehyde"),
        r(277, "[#6X3H1,#6X3H2]=[OX1]", "C aldehyde"),
        r(231, "[#6X3](=[OX1])(c)c", "C=O in benzophenone"),
        r(233, "[#6X3](=[OX1])(c)[#6]", "C=O in acetophenone"),
        r(280, "[#6X3](=[OX1])([#6])[#6]", "C ketone"),
        # nitriles, alkynes
        r(261, "[CX2](#[NX1])c", "C(N) benzonitrile"),
        r(754, "[CX2](#[NX1])[CX3,CX2]", "C in vinyl/alkynyl nitrile", analog=True),
        r(754, "[CX2]#[NX1]", "C in RCN"),
        r(925, "[CX2](#[CX2])-[CX2,CX3,c]", "conjugated alkyne C", analog=True),
        r(925, "[CX2]#[CX2]", "alkyne C"),
        # alkenes
        r(399, "[CX3](Cl)(Cl)=[CX3]", "chloroalkene C (Cl2-C=)"),
        r(227, "[CX3](Cl)=[CX3]", "chloroalkene C (ClH-C=)"),
        r(517, "[CX3H1]([OX2])=[CX3]", "vinyl ether HCOR"),
        r(518, "[CX3H0]([OX2])=[CX3]", "vinyl ether RCOR"),
        r(150, "[CX3H1](=[CX3])-[CX3]=[CX3]", "diene =CH-CH="),
        r(178, "[CX3H0](=[CX3])-[CX3]=[CX3]", "diene =CR-RC="),
        r(143, "[CX3H2]=[CX3]", "alkene C (H2-C=)"),
        r(142, "[CX3H1]=[CX3]", "alkene C (RH-C=)"),
        r(141, "[CX3H0]=[CX3]", "alkene C (R2-C=)"),
        # heteroaromatic ring carbons (single rings; fused atoms fall
        # through to the benzenoid rules)
        r(521, "[c;R1;$(c1:n:c:c:c:c:1)]", "C1 in pyridine"),
        r(522, "[c;R1;$(c1:c:n:c:c:c:1)]", "C2 in pyridine"),
        r(523, "[c;R1;$(c1:c:c:n:c:c:1)]", "C3 in pyridine"),
        r(528, "[c;R1;$(c1:n:c:c:n:c:1)]", "C in pyrazine"),
        r(531, "[c;R1;$(c1:n:c:c:c:n:1)]", "C2 in pyrimidine"),
        r(532, "[c;R1;$(c1:n:c:n:c:c:1)]", "C4 in pyrimidine"),
        r(533, "[c;R1;$(c1:c:n:c:n:c:1)]", "C5 in pyrimidine"),
        r(538, "[c;R1;$(c1:n:n:c:c:c:1)]", "C3 in pyridazine"),
        r(539, "[c;R1;$(c1:c:n:n:c:c:1)]", "C4 in pyridazine"),
        r(642, "[c;R1;$(c1:n:c:n:c:n:1)]", "C in 1,3,5-triazine"),
        r(658, "[c;R1;$(c1:[nX2]:c:c:[nX3;$(n[CX4])]:1)]", "C2 in 1-methylimidazole"),
        r(660, "[c;R1;$(c1:c:[nX3;$(n[CX4])]:c:[nX2]:1)]", "C4 in 1-methylimidazole"),
        r(661, "[c;R1;$(c1:c:[nX2]:c:[nX3;$(n[CX4])]:1)]", "C5 in 1-methylimidazole"),
        r(558, "[c;R1;$(c1:[nX2]:c:c:[nX3]:1)]", "C2 in imidazole"),
        r(560, "[c;R1;$(c1:c:[nX3]:c:[nX2]:1)]", "C4 in imidazole"),
        r(561, "[c;R1;$(c1:c:[nX2]:c:[nX3]:1)]", "C5 in imidazole"),
        r(543, "[c;R1;$(c1:[nX3]:c:c:c:1)]", "C2 in pyrrole"),
        r(544, "[c;R1;$(c1:c:[nX3]:c:c:1)]", "C3 in pyrrole"),
        r(572, "[c;R1;$(c1:o:c:c:n:1)]", "C2 in oxazole"),
        r(574, "[c;R1;$(c1:n:c:o:c:1)]", "C4 in oxazole"),
        r(575, "[c;R1;$(c1:o:c:n:c:1)]", "C5 in oxazole"),
        r(567, "[c;R1;$(c1:o:c:c:c:1)]", "C2 in furan"),
        r(567, "[c;R1;$(c1:s:c:c:c:1)]", "C2 in thiophene (furan C2)", analog=True),
        r(568, "[c;R1;$(c1:c:s:c:c:1)]", "C3 in thiophene (furan C3)", analog=True),
        r(568, "[c;R1;$(c1:c:o:c:c:1)]", "C3 in furan"),
        # substituted benzene carbons (substituent bonded outside the ring)
        r(166, "c-[OX2H1]", "C(OH) phenol"),
        r(472, "c-[OX2][#6X3](=[OX1])[OX2]", "Cipso aryl carbonate", analog=True),
        r(472, f"c-[OX2]{CO}", "Cipso phenyl ester"),
        r(199, "c-[OX2]", "C(OR) anisole / diphenyl ether"),
        r(768, f"c-{NITRO}", "C(NO2) nitrobenzene"),
        r(266, f"c-[#7X3]([#6X3]=[OX1])[#6X3]=[OX1]", "ipso C N-aryl imide",
          analog=True),
        r(988, f"c-[#7X3H0]([#6])[#6X3]=[OX1]", "ipso C N-methyl,N-phenylacetamide"),
        r(1034, "c-[#7X3H1][#6X3](=[OX1])[#7X3]", "ipso C in N-phenylurea"),
        r(266, f"c-[#7X3]{CO}", "ipso C in N-phenylacetamide"),
        r(1022, "c-[#7X3][SX4](=[OX1])=[OX1]", "C on N of N-phenyl sulfonamide"),
        r(916, f"c-[NX3H2;{AMINE_N[1:-1]}]", "C(NH2) aniline"),
        r(917, f"c-[NX3H1;{AMINE_N[1:-1]}]", "C(NHR) N-methylaniline"),
        r(918, f"c-[NX3H0;{AMINE_N[1:-1]}]", "C(NR2) N,N-dimethylaniline"),
        r(221, "c-[CX4][OX2,NX3,SX2]", "C(CH2X) benzyl alcohols/ethers/amines"),
        r(221, "c-[CX4][CX2]#[NX1]", "C(CH2CN) benzyl nitriles"),
        r(724, "c-[CX4](F)(F)F", "C(CF3) trifluoromethylbenzene"),
        r(1004, "c-[CX4;!$(C(-c)(-c)-c)]-c", "diphenylmethane Cipso (C bonded to two aryls)"),
        r(1004, "c-[CX4]-c", "Cipso of triarylmethane", analog=True),
        r(260, "c-[CX2]#[NX1]", "C(CN) benzonitrile"),
        r(165, "c-[CX3]=[CX3]", "Cipso in styrene"),
        r(519, "c-c", "biphenyl C1"),
        r(228, "c-[SX2][CX4H3]", "C(SMe) thioanisole"),
        r(735, "c-[SX2H1]", "C(S) thiophenol"),
        r(228, "c-[SX2]", "C(SR) diaryl sulfide", analog=True),
        r(489, "c-[SX3]=[OX1]", "C on S of alkyl aryl sulfoxide"),
        r(488, "c-[SX4](=[OX1])(=[OX1])[#7X3]", "C on S of sulfonamide"),
        r(488, "c-[SX4](=[OX1])=[OX1]", "C on S of aryl sulfone", analog=True),
        r(1069, "c-[Si]", "C ipso in phenyl silane"),
        r(718, "c-F", "C(F) fluorobenzene"),
        r(263, "c-Cl", "C(Cl) chlorobenzene"),
        r(729, "c-Br", "C(Br) bromobenzene"),
        r(731, "c-I", "C(I) iodobenzene"),
        r(145, f"c-{CO}", "Cipso of aryl carbonyl (benzene C)"),
        r(145, "c-[CX4][F,Cl,Br,I]", "Cipso of benzyl halide", analog=True),
        r(145, "c-[CX4]", "Cipso of alkylbenzene (benzene C)"),
        r(145, "c-[CX2]#[CX2]", "Cipso of aryl alkyne", analog=True),
        r(147, "[c;$(c(:a)(:a):a);$(c:[n,o,s])]", "fused C next to ring heteroatom", analog=True),
        r(147, "c(:a)(:a):a", "fused ring C (naphthalene C9)"),
        r(145, "[cH1]", "benzene C"),
    ]
    # ------------------------------------------------------------------
    # Nitrogen
    # ------------------------------------------------------------------
    R += [
        r(286, "[NX4H4+]", "N (NH4+)"),
        r(287, "[NX4H3+]", "N (RNH3+)"),
        r(309, "[NX4H2+]", "N (R2NH2+)"),
        r(940, "[NX4H1+]", "N (R3NH+)"),
        r(288, "[NX4H0+]", "N (R4N+)"),
        r(767, f"[$([NX3+](=[OX1])([OX1-])c),$([#7X3](=[OX1])(=[OX1])c)]",
          "N in nitro Ar-NO2"),
        r(760, NITRO, "N in nitro R-NO2"),
        r(262, "[NX1]#[CX2]c", "N benzonitrile"),
        r(753, "[NX1]#[CX2]", "N in RCN"),
        r(478, "[#7X3H2][SX4](=[OX1])=[OX1]", "N primary sulfonamide"),
        r(1021, "[#7X3H1](c)[SX4](=[OX1])=[OX1]", "N secondary N-phenyl sulfonamide"),
        r(480, "[#7X3H1][SX4](=[OX1])=[OX1]", "N secondary sulfonamide"),
        r(480, "[#7X3H0][SX4](=[OX1])=[OX1]", "N tertiary sulfonamide", analog=True),
        r(251, "[#7X3H0]([#6X3]=[OX1])[#6X3]=[OX1]", "N in N-substituted imide", analog=True),
        r(251, "[#7X3]([#6X3]=[OX1])[#6X3]=[OX1]", "N in imide"),
        r(249, "[#7X3H2][#6X3](=[OX1])[#7X3H2]", "N in urea"),
        r(1033, f"[#7X3H1]({ARYL})[#6X3](=[OX1])[#7X3]", "N: N-phenylurea"),
        r(987, f"[#7X3H0]({ARYL}){CO}", "N: N-methyl,N-phenylacetamide"),
        r(1037, f"[#7X3H0]([CX3]=[CX3]){CO}", "N: N-vinyl tertiary amide", analog=True),
        r(1037, f"[#7X3H0]{CO}", "N: tertiary amide (2004)"),
        r(265, f"[#7X3H1]({ARYL}){CO}", "N: N-phenylacetamide"),
        r(238, f"[#7X3H1]{CO}", "N: secondary amide (also urethane/urea NH)"),
        r(237, f"[#7X3H2]{CO}", "N: primary amide"),
        r(573, "[nX2;R1;$(n1:c:o:c:c:1)]", "N in oxazole"),
        r(520, "[nX2;R1;$(n1:c:c:c:c:c:1)]", "N in pyridine"),
        r(527, "[nX2;R1;$(n1:c:c:n:c:c:1)]", "N in pyrazine"),
        r(530, "[nX2;R1;$(n1:c:n:c:c:c:1)]", "N in pyrimidine"),
        r(537, "[nX2;R1;$(n1:n:c:c:c:c:1)]", "N in pyridazine"),
        r(641, "[nX2;R1;$(n1:c:n:c:n:c:1)]", "N in 1,3,5-triazine"),
        r(657, "[nX3;R1;$(n[CX4]);$(n1:c:[nX2]:c:c:1)]", "N1 in 1-methylimidazole"),
        r(659, "[nX2;R1;$(n1:c:[nX3;$(n[CX4])]:c:c:1)]", "N3 in 1-methylimidazole"),
        r(557, "[nX3;R1;$(n1:c:[nX2]:c:c:1)]", "N1 in imidazole"),
        r(559, "[nX2;R1;$(n1:c:[nX3]:c:c:1)]", "N3 in imidazole"),
        r(542, "[nX3;R1;$(n1:c:c:c:c:1)]", "N in pyrrole"),
        r(127, "[NX3H3]", "N ammonia"),
        r(900, f"[NX3H2;{AMINE_N[1:-1]};$(N[CX3]=[CX3])]", "N enamine", analog=True),
        r(901, f"[NX3H1;{AMINE_N[1:-1]};$(N[CX3]=[CX3])]", "N enamine", analog=True),
        r(902, f"[NX3H0;{AMINE_N[1:-1]};$(N[CX3]=[CX3])]", "N enamine", analog=True),
        r(900, f"[NX3H2;{AMINE_N[1:-1]}]", "N primary amines"),
        r(901, f"[NX3H1;{AMINE_N[1:-1]}]", "N secondary amines"),
        r(902, f"[NX3H0;{AMINE_N[1:-1]}]", "N tertiary amines"),
    ]
    # ------------------------------------------------------------------
    # Oxygen
    # ------------------------------------------------------------------
    R += [
        r(9999, "[OX2H2]", "TIP3P water O"),
        r(272, "[OX1-][#6X3]=[OX1]", "O in COO- carboxylate"),
        r(272, "[OX1]=[#6X3][OX1-]", "O in COO- carboxylate"),
        r(761, "[OX1]~[NX3+,NX3](~[OX1])", "O in nitro"),
        r(494, "[OX1]=[SX4](=[OX1])([#6])[#6]", "O in sulfone"),
        r(475, "[OX1]=[SX4](=[OX1])[#7X3]", "O in sulfonamide"),
        r(497, "[OX1]=[SX3]", "O sulfoxide"),
        r(771, "[OX1]=[#6X3]([OX2])[OX2]", "O= carbonate"),
        r(248, "[OX1]=[#6X3]([#7X3])[#7X3]", "O in urea"),
        r(466, "[OX1]=[#6X3]([OX2])[#7X3]", "carbamate O= (ester =O)", analog=True),
        r(253, "[OX1]=[#6X3][#7X3][#6X3]=[OX1]", "O in imide"),
        r(236, f"[OX1]=[#6X3]([#6,#1])[#7X3H0]{ARYL}", "O: C=O in N-aryl tertiary amide"),
        r(1044, "[OX1]=[#6X3H1][#7X3H0]", "O: C=O in tert formamide"),
        r(1036, "[OX1]=[#6X3]([#6])[#7X3H0]", "O: C=O in tert amide"),
        r(236, "[OX1]=[c][#7X3]", "O ring amide (pyridone)", analog=True),
        r(236, "[OX1]=[#6X3][#7X3]", "O: C=O in amide"),
        r(269, "[OX1]=[#6X3][OX2H1]", "Oc in carboxylic acid"),
        r(466, "[OX1]=[#6X3][OX2]", "=O esters"),
        r(278, "[OX1]=[#6X3][F,Cl,Br,I]", "O acyl halide"),
        r(278, "[OX1]=[#6X3H1,#6X3H2]", "O aldehyde"),
        r(281, "[OX1]=[#6X3]([#6])[#6]", "O ketone"),
        r(268, "[OX2H1][#6X3]=[OX1]", "Oh in carboxylic acid"),
        r(167, "[OX2H1]c", "O phenol"),
        r(1073, "[OX2H1][Si]", "O in SiOH silanol"),
        r(187, "[OX2H1][CX4][OX2][#6]", "O(H) hemiacetal"),
        r(171, "[OX2H1][CX4]([CX4][OX2H1])[CX4][OX2H1]", "O triols"),
        r(171, "[OX2H1][CX4][CX4]([OX2H1])[CX4][OX2H1]", "O triols"),
        r(169, "[OX2H1][CX4][CX4][OX2H1]", "O diols"),
        r(160, "[OX2H1][CX4H0]", "O mono tert. alcohols (OPLS/2020)"),
        r(154, "[OX2H1][CX4]", "O mono alcohols"),
        r(773, "[OX2][#6X3](=[OX1])[OX2]", "OS carbonate (also aryl carbonate)"),
        r(473, f"[OX2](c){CO}", "-OR phenyl ester"),
        r(467, f"[OX2]([CX3]=[CX3]){CO}", "-OR enol ester", analog=True),
        r(467, f"[OX2]{CO}", "-OR ester (also carbamate, anhydride)"),
        r(1025, "[OX2]1[CX4][CX4]1", "O epoxide"),
        r(571, "[oX2;R1;$(o1:c:n:c:c:1)]", "O in oxazole"),
        r(566, "[oX2;R1;$(o1:c:c:c:c:1)]", "O in furan"),
        r(1078, "[OX2]([Si])[#6]", "O alkyl silyl ether"),
        r(1078, "[OX2]([Si])[Si]", "O siloxane", analog=True),
        r(186, f"{ETHER_O[:-1]};$(O[CX4][OX2])]", "O acetal/hemiacetal ether"),
        r(177, "[OX2](c)c", "O diphenyl ether (OPLS/2020)"),
        r(179, "[OX2](c)[CX4]", "O anisole (OPLS/2020)"),
        r(180, "[OX2]([CX4])[CX4]", "O dialkyl ether (OPLS/2020)"),
        r(180, "[OX2]([CX3]=[CX3])[#6]", "O vinyl ether", analog=True),
    ]
    # ------------------------------------------------------------------
    # Sulfur, silicon, halogens
    # ------------------------------------------------------------------
    R += [
        r(201, "[SX2H2]", "S in H2S"),
        r(633, "[sX2;R1;$(s1:c:c:c:c:1)]", "S in thiophene (thiazole S)", analog=True),
        r(734, "[SX2H1]c", "S thiophenol"),
        r(200, "[SX2H1]", "S thiols"),
        r(203, "[SX2][SX2]", "S disulfides"),
        r(222, "[SX2](c)[CX4H3]", "S in thioanisoles"),
        r(222, "[SX2](c)[#6]", "S aryl sulfide", analog=True),
        r(202, "[SX2]([CX4])[CX4]", "S sulfides"),
        r(495, "[SX3](=[OX1])(c)[#6]", "S alkyl aryl sulfoxide"),
        r(496, "[SX3](=[OX1])([#6])[#6]", "S sulfoxide"),
        r(493, "[SX4](=[OX1])(=[OX1])([#6])[#6]", "S in sulfone"),
        r(474, "[SX4](=[OX1])(=[OX1])[#7X3]", "S in sulfonamide"),
        r(1083, "[SiX4H4]", "Si in SiH4"),
        r(1084, "[SiX4H3][OX2H1]", "Si in SiH3OH"),
        r(1070, "[SiX4H0][OX2H1]", "Si in R3SiOH"),
        r(1071, "[SiX4H1][OX2H1]", "Si in R2SiHOH"),
        r(1072, "[SiX4H2][OX2H1]", "Si in RSiH2OH"),
        r(1075, "[SiX4H0;!$([Si]([OX2])[OX2])][OX2]", "Si in R3SiOR"),
        r(1075, "[SiX4H0][OX2]", "Si with 2+ O (siloxane)", analog=True),
        r(1076, "[SiX4H1][OX2]", "Si in R2SiHOR"),
        r(1077, "[SiX4H2][OX2]", "Si in RSiH2OR"),
        r(1079, "[SiX4H0][Si]", "Si in R3SiSi"),
        r(1080, "[SiX4H1][Si]", "Si in R2SiHSi"),
        r(1081, "[SiX4H2][Si]", "Si in RSiH2Si"),
        r(1082, "[SiX4H3][Si]", "Si in H3Si-Si"),
        r(1060, "[SiX4H0]", "Si in R4Si"),
        r(1061, "[SiX4H1]", "Si in R3SiH"),
        r(1062, "[SiX4H2]", "Si in R2SiH2"),
        r(1063, "[SiX4H3]", "Si in RSiH3"),
        r(719, "[FX1]c", "F fluorobenzene"),
        r(726, "[FX1][CX4]([FX1])([FX1])c", "F in CF3 trifluoromethylbenzene"),
        r(980, "[FX1][#6X3]=[OX1]", "F in acyl fluoride"),
        r(965, "[FX1][CX4][FX1]", "F in perfluoroalkanes (CF2, CF3)"),
        r(965, "[FX1][CX4H0]([#6](F))([#6](F))[#6](F)", "F in perfluoroalkane CF"),
        r(956, "[FX1][CX4]", "F in monoalkyl fluorides"),
        r(264, "[ClX1]c", "Cl chlorobenzene"),
        r(123, "[ClX1][CX4](Cl)(Cl)Cl", "Cl CCl4"),
        r(981, "[ClX1][#6X3]=[OX1]", "Cl in acyl chloride"),
        r(398, "[ClX1][CX3](Cl)=[CX3]", "chloroalkene Cl (Cl2-C=)"),
        r(226, "[ClX1][CX3]=[CX3]", "chloroalkene Cl (ClH-C=)"),
        r(151, "[ClX1][CX4]", "Cl in alkyl chlorides"),
        r(730, "[BrX1]c", "Br bromobenzene"),
        r(982, "[BrX1][#6X3]=[OX1]", "Br in acyl bromide"),
        r(975, "[BrX1][CX4]", "Br in alkyl bromides"),
        r(732, "[IX1]c", "I iodobenzene"),
        r(1014, "[IX1][CX4]", "I iodoalkane"),
    ]
    return R


# L-OPLS charges (e), from the L-OPLS papers (see the module docstring).
L_OPLS_CHARGES = {
    "54L": -0.222, "57L": -0.148, "60LCH3": 0.074, "60LCH2": 0.074,
    "141L": 0.0, "142L": -0.16, "143L": -0.23, "144L": 0.16,
    "154L": -0.683, "155L": 0.418, "169L": -0.7, "170L": 0.435,
    "171L": -0.73, "172L": 0.465,
    "465L": 0.75, "466L": -0.55, "467L": -0.45,
}

# OPLS-AA types replaced by their L-OPLS counterparts in every (non-ANALOG)
# rule that emits them.
L_OPLS_SUBSTITUTES = {
    "154": "154L", "155": "155L", "169": "169L", "170": "170L",
    "171": "171L", "172": "172L",
}
# Saturated alkyl esters R-C(=O)-O-R' (R = alkyl or H, R' = alkyl): the
# L-OPLS 2015 ester types replace the whole 465/466/467 group, which keeps
# the group charge (-0.25 e) of OPLS-AA.  Aryl, vinyl, acrylate esters,
# carbonates and carbamates keep their OPLS-AA types.
ALKYL_ESTER_C = "[CX3](=[OX1])([CX4,#1])[OX2][CX4]"


def lopls_rules():
    """OPLS-AA rules with L-OPLS types for alkane/alkene segments, alcohols, esters."""
    R = [
        r("60LCH3", f"[#1][CX4H3;{ALKANE_SEG}]", "H on alkane CH3 (L-OPLS 2012)"),
        r("60LCH2", f"[#1][CX4H2;{ALKANE_SEG}]", "H on alkane CH2 (L-OPLS 2012)"),
        r("144L", f"[#1][CX3H1;{ISO_ALKENE}]=[CX3;{ISO_ALKENE}]",
          "H on alkene RH-C= (L-OPLS 2012)"),
        r("54L", f"[CX4H3;{ALKANE_SEG}]", "alkane CH3 (L-OPLS 2012)"),
        r("57L", f"[CX4H2;{ALKANE_SEG}]", "alkane CH2 (L-OPLS 2012)"),
        r("141L", f"[CX3H0;{ISO_ALKENE}]=[CX3;{ISO_ALKENE}]",
          "alkene R2-C= (L-OPLS 2012)"),
        r("142L", f"[CX3H1;{ISO_ALKENE}]=[CX3;{ISO_ALKENE}]",
          "alkene RH-C= (L-OPLS 2012)"),
        r("143L", f"[CX3H2;{ISO_ALKENE}]=[CX3;{ISO_ALKENE}]",
          "alkene H2-C= (L-OPLS 2012); its H keep OPLS-AA type 144"),
        r("465L", ALKYL_ESTER_C, "C=O of an alkyl ester (L-OPLS 2015)"),
        r("466L", "[OX1]=[CX3]([CX4,#1])[OX2][CX4]", "=O of an alkyl ester (L-OPLS 2015)"),
        r("467L", "[OX2]([CX4])[CX3](=[OX1])[CX4,#1]",
          "-O- of an alkyl ester (L-OPLS 2015)"),
    ]
    for t, smarts, note, analog in opls_rules():
        if not analog and t in L_OPLS_SUBSTITUTES:
            t, note = L_OPLS_SUBSTITUTES[t], f"{note} (L-OPLS 2015)"
        R.append((t, smarts, note, analog))
    return R


def oplsaa_charges():
    """{"@atom:<type>": charge} from the "In Charges" section of oplsaa.lt."""
    pattern = re.compile(r"set type @atom:(\S+)\s+charge\s+(\S+)")
    return {f"@atom:{m[1]}": float(m[2]) for m in pattern.finditer(OPLSAA_LT.read_text())}


def lopls_charges():
    charges = oplsaa_charges()
    charges.update({f"@atom:{t}": q for t, q in L_OPLS_CHARGES.items()})
    return charges


HEADER = """\
# OPLS-AA atom-typing rules for RDKit (AutoPoly SMARTSTyper)
#
# GENERATED by tools/generate_opls_fdefn.py -- do not edit by hand.
#
# Types are the @atom numbers of oplsaa.lt (OPLS-AA, Jorgensen et al.,
# J. Phys. Chem. B 2024 parameter file).  Rules are tried in order; the
# first match wins (higher Family number = earlier rule).  Rules marked
# ANALOG use the closest type for chemistry the parameter file has no type
# for; their charges are neutralised in stage 2.
"""


LOPLS_HEADER = HEADER.replace(
    "# OPLS-AA atom-typing rules", "# L-OPLS atom-typing rules").replace(
    "# Types are the @atom numbers of oplsaa.lt", "# Types are the @atom names of "
    "loplsaa.lt (L-OPLS, ...L) and\n# oplsaa.lt")


def render(rules, header=HEADER):
    n = len(rules)
    lines = [header]
    for k, (t, smarts, note, analog) in enumerate(rules):
        prio = 1000 + (n - k)  # descending: first rule wins
        tag = "ANALOG: " if analog else ""
        lines.append(
            f"# {tag}{note}\n"
            f"DefineFeature @atom:{t} [$({smarts})]\n"
            f"Family {prio}OPLS\n"
            "EndFeature\n"
        )
    return "\n".join(lines)


def write_charges(path, charges):
    with open(path, "wb") as f:
        pickle.dump(dict(sorted(charges.items())), f, protocol=4)


def main():
    for out, rules, header, charges in (
        (OUT, opls_rules(), HEADER, oplsaa_charges()),
        (LOPLS_OUT, lopls_rules(), LOPLS_HEADER, lopls_charges()),
    ):
        out.write_text(render(rules, header))
        pkl = out.with_name(out.stem + "_dict.pkl")
        write_charges(pkl, charges)
        print(f"wrote {out.relative_to(ROOT)} ({len(rules)} rules) and {pkl.name}")


if __name__ == "__main__":
    main()
