# MC Placement & Chain Growth

AutoPoly builds the initial configuration of your simulation box with Monte Carlo (MC) methods: chains are **grown** monomer-by-monomer as self-avoiding walks (SAW) in stage 1, and the chains and molecules are then **packed** into a periodic box atom by atom in stage 3. The result is a coiled, overlap-free starting structure that equilibrates far faster than a grid or an extended chain.

## Placement methods

Choose with the `strategy` parameter of `generate`:

| Value | Behavior |
|---|---|
| `"mc_random"` (default) | Atom-level random placement of the SAW-grown chains and the molecules in a periodic box; chains that do not fit are regrown in the box |
| `"grid"` | Deterministic grid placement — extended chains on a lattice; simple, but far from equilibrium |
| `"on_substrate"` | Film on a physical substrate slab — auto-selected when `substrate=` is passed; see [Substrates & Films](substrates.md) |

```python
from AutoPoly import generate, GeometryConfig, NanocompositePacking

generate(
    system,
    "polymer_mc",
    [polymer],
    force_field="oplsaa",
    strategy="mc_random",                 # atom-level packing (default)
    packing=NanocompositePacking(
        initial_density=0.35,             # box density, g/cm³ (default)
    ),
    geometry_config=GeometryConfig(
        use_mc_chain_growth=True,         # SAW chain growth (default)
        mc_max_attempts=1000,             # torsion trials per monomer
    ),
)
```

## How SAW chain growth works

1. Each chain starts from a random seed monomer.
2. Every next monomer is joined across a **junction bond** of covalent length that points along the previous monomer's open valence (the direction of the bond cut at its `[*]`, recorded when the fragment is embedded with a cap in place of the neighbouring repeat unit and relaxed with MMFF94 (UFF where MMFF94 has no parameters), `open_valence` in `geometry.json`). The cap is the neighbour's atom across the cut bond with its other heavy neighbours (over non-ring bonds), each saturated with hydrogens: an ethyl group for a CH2 of polyethylene, a tert-butyl group for the quaternary carbon of PMMA (its CH2 then opens to about 122°), an acetyl group for a carbonyl carbon (so an amide N is planar), SiMe2OH at a siloxane O (Si–O–Si 142°, against 119° with a methyl cap), a vinyl group in a polyene. A phenyl substituent becomes a methyl group. Where MMFF94 has no parameters for the capped fragment, a methyl cap is used. The junction angles therefore come from the relaxed monomer geometry (≈ tetrahedral for sp3 backbones); the **junction torsion** is drawn from a distribution set by the chemistry of the junction bond (trans for amides and esters, see below), together with the **conformation of the repeat unit** where it has rotatable backbone bonds.
3. Each trial is rejected if it leaves the growth box or if any atom comes closer than 0.65 × the sum of the van der Waals radii to an atom of the chain (pairs within two bonds across the junction excepted). (Only repeat units without open-valence data are still tested as whole spheres, with `mc_intrachain_exclude_neighbors`, default 2, bonded neighbors excluded.) When repeat-unit conformations are sampled, a trial must also leave room for the next monomer (a one-step look-ahead).
4. A monomer with no acceptable torsion makes growth backtrack 1-3 monomers; after repeated failures the chain is retried, and after 5 failed chains it falls back to deterministic placement (chains with sampled repeat-unit conformations are first retried from rigid repeat units).

`mc_bond_angle_min/max` (a deflection range, not a bond angle) only apply to geometry without open-valence data.

### Junction torsions

The torsion about the bond that joins two repeat units (backbone atom, junction atom, junction atom, backbone atom) was drawn uniformly. Amide, ester, urethane and carbonate bonds between repeat units then came out cis or strongly twisted in about a third to a half of the junctions, and MD at room temperature does not undo a cis amide or ester (a barrier of about 20 kcal/mol). Each junction is now classified on the whole chain molecule:

| Junction bond | Torsion |
|---|---|
| carbonyl (or thiocarbonyl) carbon to N, O or S: amide, ester, urethane, carbonate, thioester | trans, 180° ± 8° |
| two non-aromatic atoms that each carry a double bond (polyenes) | s-trans, 180° ± 10° |
| two sp3 atoms | rotational isomeric states: trans (1/2), gauche± (±60°, 1/4 each), ± 10° |
| anything else (aryl–O, aryl–C, sp2–sp3), ring and multiple bonds | uniform |

The distributions are stored per chain in `geometry.json` (`junction_torsions`, with the reference atoms) and in the stage-2 chain file, so MC growth, deterministic placement (the most likely torsion first) and in-box regrowth all use them. The rotational isomeric states are generic: a pilot check grows short chains of each repeat unit with them and with uniform junction torsions, and where they grow less often (PMMA, whose bulky α substituents shift its real states), that unit's junctions stay uniform (with a log message).

### Torsions inside the repeat units

A repeat unit is placed as a rigid body, so without sampling, the torsions inside it keep their embedded values (anti). Long repeat units then made chains far too extended: the CH2 runs of nylon-6 and of polyurethanes stayed straight rods, and their chains spanned up to twice the box at melt density.

With `GeometryConfig(sample_backbone_torsions=True)` (the default), every middle repeat unit gets a library of backbone conformers:

- **Rotatable backbone bonds** are the single, acyclic bonds on the path between the two connection atoms, classified as the junctions are. Amide, ester, urethane and conjugated bonds and ring bonds keep their embedded (trans) values.
- **States:** a torsion between two sp3 atoms is trans (180°) with probability 1/2 and gauche+ or gauche− (±60°) with 1/4 each, a generic rotational-isomeric-state model without chemistry-specific parameters. Any other rotatable bond (aryl–O, aryl–C, sp2–sp3 such as CH2–C(=O)) takes one of 8 values 45° apart, starting from the embedded one. Without these, repeat units with no sp3–sp3 backbone bond (bisphenol-A polycarbonate, polylactide) were rigid, and with trans junctions their chains became rigid helices that ran into themselves.
- **Library:** an unbiased sample of 64 conformations. They are drawn in stratified samples, in which every torsion has exactly these frequencies; conformations whose atoms overlap (including stand-ins for the neighbouring backbone atoms) are dropped, and the rest are collected until there are 64. A conformer's weight is its share of them. (A library used to be the 8-row sample with the fewest overlaps. Compact conformations overlap more often, so it favoured extended ones, and nylon-6 chains came out about 25% stiffer.)
- **Variants:** each conformer is a variant of its own, `<unit>_c<k>` (and the mirror image `<unit>_c<k>_T1`), with the same atoms, types and charges as the unit. Every conformer of a repeat unit a chain uses gets an `.lt` file (in-box regrowth may switch to any of them).

Chain growth draws a conformer with every junction torsion it tries.

Vinyl-type units (two backbone atoms) are a special case. Their all-trans conformer is a crankshaft: a chain of such units is straight whatever its junction torsions, so these chains coil only through gauche units. When the library is built, a short pilot chain is grown from it. If gauche units do not fit next to their neighbours, as in polyisobutylene, the library is dropped (with a log message), and the unit stays rigid with one backbone torsion at 150° so the chain can still coil.

Chain stiffness of MC-grown chains: C(n) = ⟨R²(n)⟩ / (n ⟨l²⟩) over the backbone bonds of the middle repeat units, for the largest separation n (100 chains, 30 for PMMA; atactic where it applies). For a real polymer C(n) rises to the characteristic ratio C∞ as n grows:

| Polymer (n backbone bonds) | 2.1.0 | Now | C∞ of the real polymer |
|---|---|---|---|
| polyethylene (120) | 17.0 | 7.4 | 6.7 |
| polypropylene (81) | 14.0 | 7.8 | about 6 |
| polystyrene (62) | 9.3 | 7.2 | 9.5 |
| PMMA (63) | 6.2 | 10.1 | about 8 |
| PEO (118) | 6.6 | 5.3 | |
| PDMS (81) | 12.5 | 6.7 | 6.3 |
| polylactide (117) | 20.0 | 5.1 | |
| nylon-6 (130) | 17.0 | 7.3 | about 6 |
| nylon-6,6 (144) | 50.3 | 8.4 | about 6 |
| PET (103) | 15.7 | 13.6 | |
| bisphenol-A polycarbonate (99) | 7.4 | 8.1 | |
| polyurethane BDO/HDI (131) | 59.2 | 8.0 | |

(PET and polycarbonate count the bonds through each phenylene ring, so their values are not comparable with the usual C∞.) In 2.1.0, the rigid repeat units with their anti backbone torsions made most chains rods. The rotational isomeric states are generic, without chemistry-specific energies, so the chains do not match the real polymers exactly: C is 7–10% above C∞ for polyethylene and PDMS, 20–40% above it for the nylons, polypropylene and PMMA, and 24% below it for polystyrene (5–20% in the chain size). Equilibration restores the chain statistics.

Repeat units whose backbone path has no rotatable bond (polyacetylene) have no library. Ends, rings and deterministic placement always use the unit's own conformation. Set `sample_backbone_torsions=False` for rigid repeat units (the junction torsions are still classified).

Set `use_mc_chain_growth=False` in the `GeometryConfig` to place whole chains rigidly instead of growing them.

### Rings

A ring (`topology="ring"`) is closed rather than grown, the same way with or without `use_mc_chain_growth`. The connection atoms start on a crown, a circle with the left atoms slightly above and the right atoms slightly below its plane. Each unit's chord, from its left to its right connection atom, lies along the circle, and the junction bonds between the units have their covalent lengths. Each unit is turned about its chord to point its open valences along the junction bonds without overlaps. A circle cannot match the units' own bond angles, so the ring is then relaxed one unit at a time: a unit moves wherever that improves its junctions (bond length and open-valence direction) without overlaps. Polyethylene rings of six or more units close with junction angles of 106–116°. Bulky units (polystyrene, PMMA) and rings of fewer than six units keep some junctions strained, at 75–155°; energy minimization relaxes them. The rings are rigid in the box (they are not regrown). Until this release, units sat on a circle of radius `offset × n / 2π` with 2.5–3.5 Å junction bonds, and polystyrene, PMMA and nylon rings overlapped themselves and were refused.

## Packing the box

`mc_random` places every chain and molecule at the atom level, in a box that is periodic in all three directions:

1. Instances are placed one at a time, largest first, each with a random orientation and an atom dropped into a free spot of the box.
2. Every atom must keep **1.7 Å** from the atoms of other instances (**1.2 Å** where a hydrogen is involved), through the periodic boundaries (minimum image). The test runs on a 0.25 Å voxel grid that never misses a contact.
3. A chain that does not fit as a rigid body after 300 tries is **regrown** in the box, monomer by monomer, around the instances already placed: as in chain growth, each repeat unit draws a backbone conformer from its library and each junction a torsion from its distribution. A unit may tilt at the joining atom by a thermal amount (about 4°, the room-temperature spread of a bond angle); only a unit that does not fit that way is tilted further, up to 35°. The packing report gives the tilts (`regrowth_tilt_deg`). A regrown chain is written as its own class, `<unit>__polymer_<k>`, with the typed atoms of the unit. A stage-1 chain that overlaps itself is always regrown.
4. All clearances are verified exactly at the end. An instance that cannot be placed raises a `PackingError` with the free volume of the box; nothing falls back to overlapping positions.

Chains coil through each other freely, and a chain may be longer than the box. This is the engine of the [nanocomposite](nanocomposites.md) strategy (`"nanocomposite_mc"` is the same engine), which places nanoparticle fillers first; `packing=NanocompositePacking(...)` configures both: `initial_density`, the clearances (`polymer_clearance`, `hydrogen_clearance`), `matrix_placement` (`"auto"`, `"rigid"` or `"regrow"`), `rigid_attempts`, `regrow_starts`, `max_attempts` and `seed`.

Instances appear in `system.data` in the order of the models (`polymer_1`, `polymer_2`, ..., `molecule_1`, ...). `subtract=` carve regions remove whole instances by their centroid; `conservative=True` regions remove every instance with an atom inside the region (see [Substrates & Films](substrates.md#subtract-carving-after-placement)).

## Box sizing

Without `box_size` or `box_dims`, the box is cubic and holds the system at `NanocompositePacking.initial_density`, 0.35 g/cm³ by default: dilute enough to pack, dense enough to compress quickly in NPT. An explicit `monomer_density` (monomers per Å³) only ever enlarges this box. In a benchmark of PE, PS, PMMA, nylon-6, polycarbonate and polyurethane melts (8–10 chains, 1350–4820 atoms), 29 of 30 boxes from 0.2 to 0.6 g/cm³ packed in 0.2–4.6 s; polyurethane at 0.6 g/cm³ did not. Boxes that would need more than 2²⁷ voxels (above about 128 Å) use coarser voxels.

Up to 2.1.0, `mc_random` placed each chain as a whole bounding sphere in a non-periodic box; coils could not interpenetrate, and it failed all of these boxes.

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
| `PackingError` ("Could not place matrix instance") | Lower `NanocompositePacking(initial_density=...)` or give a larger `box_size`; raise `regrow_starts` / `rigid_attempts`; MC-grown (coiled) chains pack more easily than `use_mc_chain_growth=False` rods |
| Chain growth falls back to deterministic placement | Raise `mc_max_attempts` (torsion trials per monomer, capped at 200 per visit) or check for very bulky side groups |
| False-positive collisions along a chain | Raise `mc_intrachain_exclude_neighbors` in `GeometryConfig` (2 is recommended) |
| Want rigid repeat units (the behaviour before torsion sampling) | `GeometryConfig(sample_backbone_torsions=False)` |
| Want reproducible grid layout | `strategy="grid"` |

## The mc module

Chain growth runs on a standalone subpackage — see the [mc API reference](../reference/mc.md) for `CollisionDetector`, `ChainGrowthMC`, and `MolecularPlacementMC`. The same collision machinery drives [bead-spring](bead-spring.md) generation and the film of the `on_substrate` strategy. Box packing lives in `AutoPoly.packing` (`random_mc.py`, `nanocomposite.py`, `chain_regrowth.py`).

## See also

- [Substrates & Films](substrates.md) — film-on-slab systems, rectangular `box_dims`, carve subtract
- [MC Placement tutorial](../tutorials/mc-placement.md) — grid vs MC random vs chain growth, side by side
- [generate API](../reference/generate.md) — the `strategy` and density parameters; `GeometryConfig` for the chain-growth knobs
