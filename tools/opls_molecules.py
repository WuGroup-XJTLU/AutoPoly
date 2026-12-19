"""
Molecules for the OPLS-AA typing reference (``tools/make_opls_reference.py``).

The GAFF benchmark molecules (``tools/make_gaff_reference.py``) plus
molecules that exercise OPLS-AA's environment-specific types: branching
(n/iso/neo CH3), alcohol and ether classes, amine classes, halides,
nitro/nitrile alpha carbons, carbonates, silanes, sulfur oxidation states
and polymer repeat-unit fragments.
"""
EXTRA_MOLECULES = [
    # hydrocarbons
    ("propane", "CCC"), ("isopentane", "CCC(C)C"), ("cyclopentane", "C1CCCC1"),
    ("cyclohexane", "C1CCCCC1"), ("methylcyclohexane", "CC1CCCCC1"),
    ("isobutene", "C=C(C)C"), ("1_butyne", "CC#C"), ("2_butyne", "CC#CC"),
    ("propylbenzene", "CCCc1ccccc1"), ("cumene", "CC(C)c1ccccc1"),
    ("t_butylbenzene", "CC(C)(C)c1ccccc1"), ("diphenylmethane", "c1ccccc1Cc1ccccc1"),
    ("p_xylene", "Cc1ccc(C)cc1"), ("pp_tetramer", "CC(C)CC(C)CC(C)CC(C)C"),
    ("pe_c8", "CCCCCCCC"), ("pib_dimer", "CC(C)(C)CC(C)(C)C"),
    ("pb_trans", "CC=CCCC=CC"), ("pi_cis", "C/C(C)=C\\CC/C(C)=C\\C"),
    # alcohols, ethers
    ("1_propanol", "CCCO"), ("2_propanol", "CC(C)O"), ("t_butanol", "CC(C)(C)O"),
    ("glycerol", "OCC(O)CO"), ("1_3_propanediol", "OCCCO"),
    ("benzyl_alcohol", "OCc1ccccc1"), ("methyl_t_butyl_ether", "COC(C)(C)C"),
    ("diisopropyl_ether", "CC(C)OC(C)C"), ("benzyl_methyl_ether", "COCc1ccccc1"),
    ("dimethoxymethane", "COCOC"), ("propylene_oxide", "CC1CO1"),
    ("ppo_dimer", "CC(C)OCC(C)OC"), ("ptmo_frag", "COCCCCOC"),
    # carbonyls
    ("propanal", "CCC=O"), ("butanone", "CCC(C)=O"), ("acetophenone", "CC(=O)c1ccccc1"),
    ("benzaldehyde", "O=Cc1ccccc1"), ("benzoic_acid", "OC(=O)c1ccccc1"),
    ("propionic_acid", "CCC(O)=O"), ("ethyl_propionate", "CCOC(=O)CC"),
    ("isopropyl_acetate", "CC(C)OC(C)=O"), ("t_butyl_acetate", "CC(=O)OC(C)(C)C"),
    ("phenyl_acetate", "CC(=O)Oc1ccccc1"), ("pvac_dimer", "CC(CC(C)OC(C)=O)OC(C)=O"),
    ("propylene_carbonate", "CC1COC(=O)O1"), ("diethyl_carbonate", "CCOC(=O)OCC"),
    ("pet_frag", "COC(=O)c1ccc(cc1)C(=O)OCCO"),
    ("bpa_pc_frag", "COC(=O)Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC(=O)OC"),
    # nitrogen
    ("formamide", "NC=O"), ("n_methylformamide", "CNC=O"),
    ("n_ethylacetamide", "CCNC(C)=O"), ("n_isopropylacetamide", "CC(C)NC(C)=O"),
    ("n_t_butylacetamide", "CC(C)(C)NC(C)=O"), ("benzamide", "NC(=O)c1ccccc1"),
    ("n_methyl_n_phenylacetamide", "CN(C(C)=O)c1ccccc1"),
    ("succinimide", "O=C1CCC(=O)N1"), ("diacetamide", "CC(=O)NC(C)=O"),
    ("nylon66_frag", "CC(=O)NCCCCCCNC(=O)CCCCC(=O)NC"),
    ("aramid_frag", "CC(=O)Nc1ccc(cc1)NC(=O)c1ccc(cc1)C(=O)NC"),
    ("pu_frag", "COC(=O)Nc1ccc(cc1)Cc1ccc(cc1)NC(=O)OCC"),
    ("ethylamine", "CCN"), ("triethylamine", "CCN(CC)CC"),
    ("isopropylamine", "CC(C)N"), ("t_butylamine", "CC(C)(C)N"),
    ("diisopropylamine", "CC(C)NC(C)C"), ("benzylamine", "NCc1ccccc1"),
    ("ethylenediamine", "NCCN"), ("propionitrile", "CCC#N"),
    ("isobutyronitrile", "CC(C)C#N"), ("benzyl_cyanide", "N#CCc1ccccc1"),
    ("nitroethane", "CC[N+](=O)[O-]"), ("2_nitropropane", "CC(C)[N+](=O)[O-]"),
    ("pvp_frag", "CC(CC(C)N1CCCC1=O)N1CCCC1=O"),
    ("p4vp_dimer", "CC(CC(C)c1ccncc1)c1ccncc1"),
    ("n_vinylimidazole_frag", "CC(C)n1ccnc1"),
    # halogens
    ("fluoroethane", "CCF"), ("2_fluoropropane", "CC(C)F"),
    ("perfluorobutane", "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)F"), ("cf4", "FC(F)(F)F"),
    ("1_chloropropane", "CCCCl"), ("2_chloropropane", "CC(C)Cl"),
    ("t_butyl_chloride", "CC(C)(C)Cl"), ("1_bromopropane", "CCCBr"),
    ("2_bromopropane", "CC(C)Br"), ("1_iodopropane", "CCCI"),
    ("2_iodopropane", "CC(C)I"), ("vinylidene_chloride", "C=C(Cl)Cl"),
    ("benzyl_chloride", "ClCc1ccccc1"),
    # sulfur
    ("ethanethiol", "CCS"), ("2_propanethiol", "CC(C)S"),
    ("diethyl_sulfide", "CCSCC"), ("diethyl_disulfide", "CCSSCC"),
    ("thioanisole", "CSc1ccccc1"), ("methyl_phenyl_sulfoxide", "CS(=O)c1ccccc1"),
    ("diethyl_sulfoxide", "CCS(=O)CC"), ("ethyl_methyl_sulfone", "CCS(=O)(=O)C"),
    ("psu_frag", "COc1ccc(cc1)S(=O)(=O)c1ccc(cc1)OC"),
    ("pps_frag", "Cc1ccc(cc1)Sc1ccc(C)cc1"),
    # silicon
    ("tetramethylsilane", "C[Si](C)(C)C"), ("trimethylsilane", "C[SiH](C)C"),
    ("trimethylsilanol", "C[Si](C)(C)O"), ("methoxytrimethylsilane", "CO[Si](C)(C)C"),
    ("pdms_frag", "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C"),
    ("phenyltrimethylsilane", "C[Si](C)(C)c1ccccc1"),
    # heteroaromatics
    ("2_methylpyridine", "Cc1ccccn1"), ("pyrazine", "c1cnccn1"),
    ("pyridazine", "c1ccnnc1"), ("2_methylfuran", "Cc1ccco1"),
    ("1_methylimidazole", "Cn1ccnc1"),
]
