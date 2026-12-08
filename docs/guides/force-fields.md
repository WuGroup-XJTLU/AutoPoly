# Force Fields

AutoPoly supports six built-in force fields plus an optional OpenFF backend. Pass one as the `force_field` string to `generate`:

| Force Field | Value | Best For | Limitations |
|------------|-------|----------|-------------|
| **OPLS-AA** | `"oplsaa"` | General organic polymers, biomolecules | May lack parameters for exotic chemistries |
| **LOPLS** | `"lopls"` | Liquid-phase, better densities | Less extensive than OPLS-AA |
| **GAFF** | `"gaff"` | Small molecules, drug-like compounds | Charges need care (see below) |
| **GAFF2** | `"gaff2"` | Updated GAFF, improved parameters | Newer, less extensively tested |
| **DREIDING** | `"dreiding"` | Generic systems, metals, inorganics | Generic parameters, less accurate for organics |
| **COMPASS** | `"compass"` | Commercial polymers, condensed phases | Class II — needs the LAMMPS CLASS2 package |
| **OpenFF (Sage)** | `"openff"` | SMIRNOFF direct chemical perception, broad organic coverage | Optional dependency (openff-toolkit; NAGL needs Python ≤ 3.12); no `topology="ring"` yet; not supported by the reactor |

## The force fields in detail

### OPLS-AA — `"oplsaa"`

The safe default for organic systems. Extensively parameterized and validated, with wide coverage of organic functional groups and a large literature base. Best for commodity polymers (PE, PP, PS), organic liquids, and biomolecules. The bundled OPLS-AA 2024 table also covers hydrogens on sp3 carbons adjacent to amide, imide, urea, and carbamate nitrogen using the existing OPLS-AA type 911.

*Citation: Jorgensen et al., J. Am. Chem. Soc. 1996, 118, 11225–11236.*

### LOPLS — `"lopls"`

OPLS re-optimized for the liquid phase: better densities and enthalpies of vaporization for condensed systems. A good choice for polymer melts and solutions where density accuracy matters.

*Citation: Siu et al., J. Chem. Theory Comput. 2012, 8, 1459–1470.*

### GAFF — `"gaff"`

The general AMBER force field — comprehensive coverage of organic and drug-like molecules, and the standard choice for small-molecule solvents and mixed systems. AutoPoly assigns Gasteiger charges automatically; for production runs replace them with AM1-BCC or RESP charges in `system.in.charges`.

*Citation: Wang et al., J. Comput. Chem. 2004, 25, 1157–1174.*

### GAFF2 — `"gaff2"`

GAFF with improved bond, angle, and torsional parameters. The bundled
`gaff2.lt` is generated in full from **GAFF2 2.2.30 (Oct 2025)**; its source
SHA-256 and conversion command are recorded in the file header. GAFF and GAFF2
use separate parameter files (`gaff.lt` and `gaff2.lt`, respectively).

The previous AutoPoly snapshot was based on **GAFF2 2.11 (May 2016)** and
additionally contained local `nu`/`nv` approximations; its own header did not
record that version. The `force_field="gaff2"` API remains unchanged, but it
now always selects 2.2.30. There is no separate runtime selector for the old
parameter set; the previous file remains available through git history.

GAFF2 atom typing uses a vendored **AmberTools 26.0**
`antechamber → bondtype → atomtype` chain and the pinned
`ATOMTYPE_GFF2.DEF`; it does not use the manually maintained GAFF SMARTS
table. No system AmberTools installation or `AMBERHOME` is required. This
backend currently supports **Linux x86-64** and produces a
`py3-none-manylinux_2_17_x86_64` wheel. AmberTools 26.0 and GAFF2 2.2.30 are
software and force-field versions, respectively, not the same version label.
See `AutoPoly/extern/ambertools/licenses/` for the GPL/cifparse notices,
source provenance, and the restriction on publishing artifacts before the
corresponding-source obligations are addressed.

Charges are unchanged: AutoPoly still computes Gasteiger charges separately;
the typing backend does not calculate AM1-BCC or RESP2 charges.

**Missing parameters need explicit review.** The full parameter table does not
contain a direct entry for every atom-type combination. The current pipeline
does not automatically add `parmchk2` or handwritten fallback parameters, and
zero generated impropers may be written as `improper_style none`. Always
inspect interaction counts in `system.data` and the generated coefficients;
a successful LAMMPS `run 0` alone does not establish force-field completeness.

### DREIDING — `"dreiding"`

A generic force field with near-universal element coverage, including metals and inorganics. Ideal for exploratory structure generation and systems lacking specific parameters — but too approximate for quantitative production properties of organics.

*Citation: Mayo et al., J. Phys. Chem. 1990, 94, 8897–8909.*

### COMPASS — `"compass"`

A Class II force field (with cross-terms) validated extensively against commercial polymers — excellent densities and mechanical properties for polyolefins, polyesters, and polyamides. Requires LAMMPS built with the CLASS2 package.

*Citation: Sun, J. Phys. Chem. B 1998, 102, 7338–7364.*

### OpenFF (Sage) — `"openff"` (optional)

The [Open Force Field](https://github.com/openforcefield/openff-toolkit) SMIRNOFF force field (Sage family) — parameters are assigned by direct chemical perception (SMARTS matching on the whole molecule) instead of fixed atom types, and partial charges come from the [NAGL](https://github.com/openforcefield/openff-nagl) graph neural network (AM1-BCC quality, no QM needed). A good choice for novel chemistries where type-based tables lack coverage, and when you want AM1-BCC-like charges without an AmberTools license.

```python
generate(system, "peo_openff", [polymer], force_field="openff")
# optional overrides:
# generate(..., force_field="openff",
#          typer_options={"offxml": "openff-2.2.1.offxml",
#                         "charge_method": "nagl"})   # "am1bcc" | "gasteiger"
```

Install separately (not an AutoPoly dependency):

```bash
conda install -c conda-forge openff-toolkit openff-nagl   # recommended
# or: pip install "AutoPoly[openff]"
```

Notes:

- **Charges**: NAGL GNN by default; `charge_method="am1bcc"` (AmberTools) or `"gasteiger"` (RDKit) are fallbacks. Gasteiger is the only option on Python 3.13, where NAGL's DGL dependency has no wheels.
- **Ring polymers** (`topology="ring"`) are not supported yet (raises `ValidationError`).
- The **reactor** (bond-breaking workflows) does not support `openff`.
- Under the hood each system gets a generated `openff.lt` parameter file and all bonded terms are written explicitly (no "By Type" inference), so the LAMMPS output contains exactly the interactions SMIRNOFF assigned.

*Citations: Mobley et al., J. Chem. Theory Comput. 2018, 14, 6076–6092 (SMIRNOFF); Boothroyd et al., J. Chem. Theory Comput. 2023, 19, 3566–3576 (Sage).*

## Choosing: a decision tree

```
System type?
│
├─ Polymer only
│  ├─ Commodity (PE, PP, PS) → OPLS-AA or LOPLS
│  ├─ Commercial/industrial  → COMPASS
│  └─ Novel/exploratory      → OPLS-AA, or DREIDING for a first look
│
├─ Small molecules only
│  ├─ Organic solvents  → GAFF or GAFF2
│  └─ Simple molecules  → OPLS-AA or GAFF
│
├─ Mixed (polymer + solvent)
│  ├─ Organic solvent → GAFF / GAFF2 (handles both)
│  └─ Aqueous         → GAFF (with TIP3P-style water) or OPLS-AA
│
└─ Special systems
   ├─ Metals, MOFs, inorganics → DREIDING
   └─ High-accuracy polymer properties → COMPASS
```

## Common pitfalls

### Don't mix force fields across components

One `generate` call uses one force field for everything in `models`. That is the correct behavior — never combine, say, an OPLS-AA polymer with a GAFF solvent in one box without validated combination rules:

```python
# GOOD: one force field covers all components
generate(
    system,
    "compatible_system",
    [polymer, solvent],
    force_field="gaff",
)
```

### Treat Gasteiger charges as a starting point

AutoPoly assigns Gasteiger (partial equalization) charges automatically for GAFF/GAFF2. They are fine for setup and testing, but for production runs compute AM1-BCC charges with Antechamber (or RESP with your QM package) and edit them into `system.in.charges`.

### Don't use DREIDING for final numbers

DREIDING's generic parameters are for exploration. Generate and equilibrate the structure with DREIDING if nothing else covers your chemistry, then rebuild with a specific force field for production.

## Validate before production

1. **Compare with literature** for similar systems.
2. **Benchmark basic properties** (density, energy) against experiment — if off by more than ~10%, reconsider the force field.
3. **Start small** (10–20 chains, DOP ≈ 50) before scaling up.

## See also

- [Force Field Comparison tutorial](../tutorials/force-field-comparison.md) — the same polymer built with all six
- [Gasteiger charges example](../tutorials/index.md) — automatic charge assignment with GAFF
- [generate API](../reference/generate.md) — the `force_field` parameter
