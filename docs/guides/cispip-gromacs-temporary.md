# Temporary cis-PIP Melt to GROMACS Workflow

This guide describes the temporary workflow for building a pure cis-1,4-polyisoprene (cis-PIP) melt with `nanocomposite_mc` and converting the resulting LAMMPS coordinates to GROMACS.

The workflow uses:

1. `nanocomposite_mc` without fillers, with the box sized from the polymer mass and `initial_density`;
2. the existing obstacle-aware chain regrowth and periodic collision checks;
3. `tools/convert_pip_lammps_to_gromacs.py` to reorder every chain into the atom order of one external 262-atom `chain.itp`.

!!! warning "Temporary, deliberately narrow contract"
    The converter supports only pure, linear, 20-unit cis-PIP chains with 262 atoms per chain. It does not support fillers, substrates, small molecules, grafts, rings, other chain lengths, or other polymer chemistries. It is not a general LAMMPS-to-GROMACS converter or a stable coordinate-export API.

## Workflow at a glance

```text
20-unit cis-PIP complement SMILES
        |
        v
AutoPoly geometry and OPLS-AA typing
        |
        v
nanocomposite_mc, no fillers
initial_density + chain regrowth + PBC checks
        |
        v
system.data + system.lt + chain.json + geometry.json
        |
        v
tools/convert_pip_lammps_to_gromacs.py
        |
        +-- system.gro       coordinates in chain.itp order
        +-- system.top       one chain moleculetype, N instances
        +-- atom_map.csv     explicit source/target atom correspondence
```

The original `system.data` is read-only in this workflow. Atom IDs are reordered in memory for GROMACS; no reordered LAMMPS data file is written.

## Prerequisites

Run all commands from the AutoPoly repository root and use the Python environment in which AutoPoly and its dependencies are installed.

The conversion requires these two matching external files:

- a 262-atom GROMACS `chain.itp` for one 20-unit cis-PIP chain;
- its corresponding `cispip20_atom_map.csv`, which maps `(target_unit_index, role)` to the target atom index, name, and element.

On the machine where this workflow was developed, set:

```bash
CHAIN_ITP=/home/jrf/simulation/NN_MLP_transibility_research/calculations/cispip_aa_md_20261110/smoke_gmxauto_automem/chain.itp
TARGET_ATOM_MAP=/home/jrf/simulation/NN_MLP_transibility_research/calculations/cispip_h5_resp2/cispip20_atom_map.csv
```

Adjust both paths when using another machine. The `.itp` and CSV must remain a matched pair.

GROMACS is not needed to build or convert the system. It is needed only for the optional `gmx grompp` check.

## 1. Build a filler-free cis-PIP melt

The following example builds two chains with 20 units each at an initial density of 0.2 g/cm³. Save it as a Python file outside the repository or run it with the project's Python interpreter.

```python
from AutoPoly import Polymer, System, generate
from AutoPoly.packing import NanocompositePacking

sequence = (
    [r"C/C(C)=C\C[*]"]
    + [r"[*]C/C(C)=C\C[*]"] * 18
    + [r"[*]C/C(C)=C\C"]
)

polymer = Polymer(
    chain_num=2,
    sequence=sequence,
    topology="linear",
    tacticity="atactic",
)

result = generate(
    System(out="cispip_melt_out"),
    "pip20_seed1",
    [polymer],
    force_field="oplsaa",
    strategy="nanocomposite_mc",
    box_size=None,
    run_moltemplate=True,
    rng_seed=1,
    packing=NanocompositePacking(
        initial_density=0.2,
        matrix_placement="regrow",
        regrow_starts=40,
        seed=1,
    ),
)

print(result.report["box"])
print(result.report["loading"])
print(result.report["regrown_chains"])
print(result.report["intrachain"])
```

The project is written to:

```text
cispip_melt_out/pip20_seed1/
```

Important settings:

| Setting | Purpose |
|---|---|
| `strategy="nanocomposite_mc"` | Explicitly selects the atom-level packing strategy even though no `Nanoparticle` is supplied. |
| `box_size=None` | Enables automatic box sizing instead of using a fixed box. |
| `initial_density=0.2` | Sizes the box from the total polymer mass at 0.2 g/cm³. This is an initial packing density, not an equilibrated density. |
| `matrix_placement="regrow"` | Regrows every linear chain with the existing obstacle-aware grower. |
| `regrow_starts=40` | Allows multiple in-box regrowth attempts if a trial cannot be placed. |
| `rng_seed=1` and `packing.seed=1` | Makes the seed choices explicit. The explicit packing seed controls the packing stage. |

For the two-chain example above, the verified box side is approximately 28.2963 Å and the final system contains 524 atoms.

Keep the complete project directory. The converter needs not only `system.data`, but also:

```text
geometry/geometry.json
build/oplsaa/units.json
build/oplsaa/poly_N.chain.json
moltemplate/input/system.lt
system.data
```

### If packing fails

A failed placement must not be bypassed by disabling collision checks or reducing clearances to hide overlaps. Use a less dense starting box or increase the existing placement/regrowth attempt budget, then rerun into a new project directory.

The initial density is only a construction choice. Minimization and equilibration are still required before production MD.

## 2. Convert the project to GROMACS

Set the project and output paths:

```bash
PROJECT=cispip_melt_out/pip20_seed1
GROMACS_OUT=cispip_melt_out/pip20_seed1_gromacs
```

Then run:

```bash
python tools/convert_pip_lammps_to_gromacs.py \
  --project "$PROJECT" \
  --force-field oplsaa \
  --chain-itp "$CHAIN_ITP" \
  --target-atom-map "$TARGET_ATOM_MAP" \
  --output-dir "$GROMACS_OUT"
```

Use the AutoPoly environment's Python executable if `python` does not point to that environment. For example, on the development machine:

```bash
/home/jrf/program/miniconda/envs/autopoly/bin/python \
  tools/convert_pip_lammps_to_gromacs.py \
  --project "$PROJECT" \
  --force-field oplsaa \
  --chain-itp "$CHAIN_ITP" \
  --target-atom-map "$TARGET_ATOM_MAP" \
  --output-dir "$GROMACS_OUT"
```

Successful output for two chains is similar to:

```text
Converted 2 chain(s), 524 atom(s)
Box: 2.82964 x 2.82964 x 2.82964 nm
Wrote: cispip_melt_out/pip20_seed1_gromacs/system.gro
Wrote: cispip_melt_out/pip20_seed1_gromacs/system.top
Wrote: cispip_melt_out/pip20_seed1_gromacs/atom_map.csv
```

The output directory may be new or already exist, but the converter refuses to overwrite an existing `system.gro`, `system.top`, or `atom_map.csv`. Choose another output directory for a new conversion.

## 3. Understand the generated files

### `system.gro`

The coordinate file contains every chain in `chain.itp` atom order:

```text
chain 1: target atoms 1..262
chain 2: target atoms 1..262
...
```

GROMACS atom numbering is continuous across the whole system. Coordinates are converted from Angstrom to nanometres. The converter applies only the uniform origin shift:

```text
r_gromacs = (r_lammps - box_lo) / 10
```

It does not wrap atoms independently. This preserves continuous chains and does not create artificial cross-box bonds. Coordinates may therefore still lie outside the primary box; this is valid input for GROMACS periodic-boundary handling.

The `.gro` file contains coordinates and the orthorhombic box, but no velocities. Standard `.gro` coordinate precision is 0.001 nm.

### `system.top`

The topology contains the existing GAFF/RESP2 combination rules used by the target chain topology:

```text
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
     1         2          yes        0.5      0.8333
```

It then includes the absolute path of the supplied `chain.itp` and declares all chains as repeated instances of one molecule type:

```text
[ molecules ]
chain    2
```

The GROMACS atom types, charges, bonded terms, and nonbonded parameters come from the supplied `chain.itp`. They are not translated from AutoPoly's OPLS-AA `system.data` or `system.in.settings`. The OPLS-AA build directory is used to recover AutoPoly's atom ordering and chain structure, not to parameterize the GROMACS topology.

If the target `chain.itp` is moved, update the absolute `#include` path in `system.top` or regenerate the output.

### `atom_map.csv`

This file is the explicit audit trail between the source LAMMPS data and the GROMACS output. There is one row per atom.

| Column | Meaning |
|---|---|
| `gromacs_atom_index` | One-based atom index in the complete `.gro` system. |
| `mol_id` | Source LAMMPS molecule ID. |
| `chain_instance` | Final instance name in `system.lt`, such as `polymer_1`. |
| `unit_id` | AutoPoly unit ID, such as `poly_1`. |
| `data_atom_id` | Original atom ID in `system.data`. |
| `monomer_index` | Zero-based monomer position in the AutoPoly chain, 0–19. |
| `variant` | AutoPoly monomer variant, including any `_T1` variant. |
| `local_atom_index` | Zero-based atom position inside that monomer variant. |
| `geometry_map_num` | Atom-map number recorded in `geometry.json`. |
| `target_unit_index` | One-based unit index in the target CSV, 1–20. |
| `role` | Chemical atom role used to join the AutoPoly template to the target CSV. |
| `target_atom_index` | Atom index within the 262-atom `chain.itp`. |
| `target_atom_name` | Atom name written to `.gro`, matching `chain.itp`. |
| `element` | Element checked on both sides of the mapping. |
| `lammps_atom_type` | Source LAMMPS atom type, retained for traceability only. |

The reliable AutoPoly-side identity is `(chain_instance, monomer_index, local_atom_index)`. `geometry_map_num` is retained as metadata but is not a whole-chain unique key: variants are reused at multiple monomer positions.

For each chain, the mapping gives the permutation:

```text
chain.itp target_atom_index <- system.data data_atom_id
```

All chains share the same target topology, but each chain has its own source-data IDs and coordinates.

## 4. Checks performed by the converter

The converter stops instead of guessing when an input is inconsistent. Before writing output, it checks:

- every unit is a film polymer with linear topology;
- every chain has exactly 20 monomers and 262 atoms;
- the monomer atom counts are 14 at both ends and 13 for each internal unit;
- the target CSV has exactly 262 unique target atoms and all required roles;
- `chain.itp` atom indices and names match the target CSV;
- the source and target elements agree at every mapped atom;
- source and target atom IDs are covered exactly once per chain;
- data molecule groups agree with the final `system.lt` instance order;
- every source chain has 261 bonds;
- after applying the atom permutation, every chain's bond set is exactly equal to `chain.itp [ bonds ]`;
- coordinates are finite and the box is orthorhombic.

A bond-graph mismatch means that the monomer templates, target CSV, and `chain.itp` do not describe the same atom-level chain. Do not repair it by guessing from atom names or by manually deleting bonds.

## 5. Check the topology with GROMACS

Use an MDP appropriate for the box and the intended simulation. For example, the reference files on the development machine include:

```bash
EM_MDP=/home/jrf/simulation/NN_MLP_transibility_research/calculations/cispip_aa_md_20261110/smoke_gmxauto_automem/em.mdp
GMX=/home/jrf/program/gromacs2024.5/bin/gmx
```

Run:

```bash
"$GMX" grompp \
  -f "$EM_MDP" \
  -c "$GROMACS_OUT/system.gro" \
  -p "$GROMACS_OUT/system.top" \
  -o "$GROMACS_OUT/em.tpr" \
  -po "$GROMACS_OUT/mdout.mdp"
```

Do not use `-maxwarn` to hide a topology or box error.

!!! warning "The reference 1.8 nm cutoff does not fit the 0.2 g/cm³ two-chain box"
    The two-chain example has a box side of about 2.82964 nm, so half the shortest box vector is about 1.41482 nm. The reference `em.mdp` uses `rvdw = 1.8` and `rcoulomb = 1.8` nm. GROMACS therefore rejects that particular small-box/MDP combination because the cutoff exceeds half the box width.

    Use a box and MDP that satisfy GROMACS' cutoff constraint. Changing the cutoff or the box is a simulation-parameter decision; the temporary converter does not choose it automatically.

The generated topology and coordinates were accepted by `grompp` with the reference MDP for the verified 8.0 nm-box sample. No MD run or scientific equilibration validation is implied by that parser check.

## 6. Periodic coordinates and downstream wrapping

`nanocomposite_mc` uses minimum-image distances during placement and verification, but it does not wrap every final atom into the primary box. Chain regrowth writes continuous whole-chain coordinates.

The conversion deliberately preserves that representation. Do not apply an independent modulo operation to each atom: doing so can split a continuous chain across periodic images.

If a downstream visualization or analysis requires whole molecules in the primary cell, use a molecule-aware GROMACS PBC operation after creating a suitable `.tpr`, rather than changing the converter to wrap individual atoms.

## 7. Common errors

### `nanocomposite_mc found no filler units`

The source tree does not contain the filler-free packing change described here. Use the updated `AutoPoly/packing/nanocomposite.py`, and select `strategy="nanocomposite_mc"` explicitly.

### `Could not place matrix instance`

The requested density and conformation could not be placed within the existing attempt budget and clearance rules. Retry with a lower initial density or a larger regrowth/placement budget. Do not disable collision checks.

### `refusing to overwrite existing output file(s)`

Select a new `--output-dir`. The converter does not replace an existing conversion.

### `data bond graph does not match chain.itp`

The explicit atom permutation produces a different bond graph from the target topology. Check that:

- the three complement SMILES exactly match this guide;
- every chain has 20 units;
- the supplied `chain.itp` and target CSV are the intended matched pair;
- the project directory contains the final `system.lt`, `chain.json`, and `geometry.json` from the same run.

Do not substitute a mapping based on atom names.

### `Invalid order for directive atomtypes`

Regenerate `system.top` with the current converter. Older temporary output omitted the required `[ defaults ]` block before including `chain.itp`.

### `The cut-off length is longer than half the shortest box vector`

The MDP cutoff is incompatible with the current box. See the small-box warning above; this is not an atom-mapping failure.

### Unsupported unit, ring, chain length, or triclinic box errors

These inputs are outside the temporary converter's contract. Use or develop a different exporter rather than weakening its checks.

## Scope and validation limits

- The tool converts coordinates and atom ordering; it does not convert OPLS-AA parameters into GAFF/RESP2 parameters.
- It writes no MDP, velocities, run script, or equilibrated structure.
- It does not produce a reordered LAMMPS data file.
- It preserves unwrapped whole-chain coordinates and performs no atom-wise wrapping.
- A successful conversion and `grompp` run establish file and topology consistency, not force-field completeness, density equilibration, or MD stability.
- The generated system remains a starting point for minimization and equilibration using simulation parameters reviewed for the actual box and scientific system.
