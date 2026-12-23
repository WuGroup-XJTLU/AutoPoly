# MC Placement & Chain Growth

AutoPoly builds the initial configuration of your simulation box with Monte Carlo (MC) methods: chains are **grown** monomer-by-monomer as self-avoiding walks (SAW), and whole molecules are **placed** with collision detection. The result is a coiled, overlap-free starting structure that equilibrates far faster than a grid or an extended chain.

## Placement methods

Choose with the `strategy` parameter of `generate`:

| Value | Behavior |
|---|---|
| `"mc_random"` (default) | Monte Carlo placement with SAW chain growth — realistic coiled conformations |
| `"grid"` | Deterministic grid placement — extended chains on a lattice; simple, but far from equilibrium |
| `"on_substrate"` | Film on a physical substrate slab — auto-selected when `substrate=` is passed; see [Substrates & Films](substrates.md) |

```python
from AutoPoly import generate, GeometryConfig

generate(
    system,
    "polymer_mc",
    [polymer],
    force_field="oplsaa",
    strategy="mc_random",                 # Monte Carlo placement (default)
    mc_max_attempts=10000,                # max placement attempts
    monomer_density=0.085,                # target density (monomers / Å³)
    geometry_config=GeometryConfig(
        use_mc_chain_growth=True,         # SAW chain growth (default)
        mc_max_attempts=1000,             # torsion trials per monomer
    ),
)
```

## How SAW chain growth works

1. Each chain starts from a random seed monomer.
2. Every next monomer is joined across a **junction bond** of covalent length that points along the previous monomer's open valence (the direction of the bond cut at its `[*]`, recorded when the fragment is embedded with methyl caps and relaxed with MMFF94 (UFF where MMFF94 has no parameters), `open_valence` in `geometry.json`). The junction angles therefore come from the relaxed monomer geometry (≈ tetrahedral for sp3 backbones); only the **junction torsion** is sampled, uniformly.
3. Each trial is rejected if it leaves the growth box, if monomer spheres collide (with `mc_intrachain_exclude_neighbors`, default 2, bonded neighbors excluded) or if any atom comes closer than 0.65 × the sum of the van der Waals radii to an atom of the chain (pairs within two bonds across the junction excepted).
4. A monomer with no acceptable torsion makes growth backtrack 1-3 monomers; after repeated failures the chain is retried, and after 5 failed chains it falls back to deterministic placement.

Within a monomer the backbone torsions are anti; for vinyl-type monomers (two backbone atoms) one is set to 150° so that consecutive junction bonds are not parallel and the chain can coil. `mc_bond_angle_min/max` (a deflection range, not a bond angle) only apply to geometry without open-valence data.

Set `use_mc_chain_growth=False` in the `GeometryConfig` to place whole chains rigidly instead of growing them.

## Box sizing

Boxes are sized from SAW scaling — `N^0.6 × bond_length` for a chain of `N` monomers — combined with the target `monomer_density`, rather than the fully extended chain length. This produces compact, realistic boxes at low initial density, leaving room for overlap-free placement before NPT compression.

## Reproducibility

Pass `rng_seed=` to `generate()` to control every stochastic stream in the
three-stage pipeline. The master seed is split into fixed, independent
sub-seeds for conformer embedding (RDKit ETKDG), MC chain growth, box
packing, and built-in substrate slab construction; changing how many random
numbers one stage draws cannot shift another stage's sequence.

Stage-level values override the derived sub-seeds:
`GeometryConfig(conformer_seed=...)`, `GeometryConfig(rng_seed=...)`, and
`SubstrateSpec(slab_seed=...)` keep their explicit values. Without a master
seed, each stage keeps its previous behavior (unseeded global streams, with
conformer embedding defaulting to seed 42).

`strategy="grid"` has no random component and is unaffected by `rng_seed`.
Atactic choices and the isotactic chirality are re-drawn from the master seed
on copies of the `Polymer` models (the objects you pass keep the choices they
drew with Python's `random` at construction).

```python
generate(system, "polymer_mc", [polymer], rng_seed=2026)
```

## Tuning guide

| Symptom | Knob |
|---|---|
| Placement fails / "max attempts exceeded" | Lower `monomer_density` (looser box), raise `mc_max_attempts` |
| Chain growth falls back to deterministic placement | Raise `mc_max_attempts` (torsion trials per monomer, capped at 200 per visit) or check for very bulky side groups |
| False-positive collisions along a chain | Raise `mc_intrachain_exclude_neighbors` in `GeometryConfig` (2 is recommended) |
| Want reproducible grid layout | `strategy="grid"` |

## The mc module

The placement engine is a standalone subpackage — see the [mc API reference](../reference/mc.md) for `CollisionDetector`, `ChainGrowthMC`, and `MolecularPlacementMC`. The same collision machinery drives [bead-spring](bead-spring.md) generation.

## See also

- [Substrates & Films](substrates.md) — film-on-slab systems, rectangular `box_dims`, carve subtract
- [MC Placement tutorial](../tutorials/mc-placement.md) — grid vs MC random vs chain growth, side by side
- [generate API](../reference/generate.md) — the `strategy` and density parameters; `GeometryConfig` for the chain-growth knobs
