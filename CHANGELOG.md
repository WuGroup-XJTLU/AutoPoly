# Changelog

All notable changes to AutoPoly are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`extra_parameters`** (`generate()` and `BoxPacker`): moltemplate .lt
  files with bonded parameters the force field lacks, imported right after
  the force-field file (their rules also override the force field's for
  the same atom types). See "Missing bonded parameters" in
  `docs/guides/force-fields.md`.
- **`GeometryConfig.sample_backbone_torsions`** (default True): MC chain
  growth samples the backbone torsions inside the repeat units (see
  Changed and "Torsions inside the repeat units" in
  `docs/guides/mc-placement.md`).
- **L-OPLS hosts for nanoparticle fillers**: the qualification matrix
  now lists `lopls` wherever OPLS-AA is qualified (silica with INTERFACE
  or CLAYFF, alumina, graphene/CNT, gold, silver), each with its own
  LAMMPS smoke test; L-OPLS has the OPLS-AA functional form and geometric
  mixing. It was left out because its polymer typing failed in moltemplate
  before 2.1.0. Grafted silica (`silyl_ether`) stays OPLS-AA only: the
  linkage terms come from OPLS-AA.
- **`seed=` for bead-spring models** (`BeadSpringPolymer`,
  `BeadSpringPolymer.kremer_grest`, `BeadSpringSystem`): the SAW,
  geometric and MC configurations and the CG filler placement draw from
  the model's own random generator, so a seeded build is reproducible
  without touching numpy's global RNG. Without `seed`, `np.random.seed`
  controls them as before.

### Changed

- **MC chain growth samples the torsions inside the repeat units**
  (output change for MC-grown chains whose middle repeat units have a
  rotatable backbone bond: PE, PP, PS, PVC, PEO, PDMS, nylons, polyesters,
  polycarbonates, polyurethanes, ...) — a repeat unit was placed as a
  rigid body with its backbone torsions anti, so only the junction
  torsions were sampled and long repeat units were straight rods: nylon-6
  and polyurethane chains came out two to three times too extended, and at
  melt density atom-level packing rejected them for spanning more than
  twice the box. Every middle repeat unit now gets a library of up to 64
  backbone conformers (each sp3-sp3 backbone torsion trans with
  probability 1/2, gauche+/- with 1/4 each; other single bonds such as
  aryl-O, aryl-C and CH2-C(=O) one of 8 values 45 deg apart; amide, ester,
  conjugated and ring bonds keep their value; an unbiased sample of 64
  overlap-free conformations), written as variants `<unit>_c<k>` with the
  unit's atoms, types and charges, and growth draws one with every
  junction torsion, with a one-step look-ahead. Together with the next
  entries (junction torsions, caps, atom-level tests), the chain
  stiffness C(n) = <R^2(n)>/(n <l^2>) at the largest n (100 chains)
  against 2.1.0: polyethylene 120 bonds 17.0 -> 7.4 (real C_inf 6.7),
  polypropylene 14.0 -> 7.8 (about 6), polystyrene 9.3 -> 7.2 (9.5),
  PMMA 6.2 -> 10.1 (about 8), PDMS 12.5 -> 6.7 (6.3), nylon-6 17.0 -> 7.3
  (about 6), nylon-6,6 50 -> 8.4, BDO/HDI polyurethane 59 -> 8.0,
  polylactide 20.0 -> 5.1, PEO 6.6 -> 5.3. The table is in "Torsions
  inside the repeat units" in `docs/guides/mc-placement.md`. Vinyl units
  whose gauche conformers do not fit next to their neighbours
  (polyisobutylene) stay rigid, as before: their all-trans conformer alone
  would make a straight crankshaft. `GeometryConfig(sample_backbone_torsions=False)` restores
  rigid repeat units. Mirror images, backbone conformers and
  position-specific types (`_p<pos>`) combine (`<unit>_p<pos>_c<k>_T1`),
  for every force field including OpenFF.
- **Junction torsions follow the chemistry of the junction bond**
  (output change for linear chains grown by MC, placed deterministically
  or regrown in the box) — the torsion about the bond joining two repeat
  units was drawn uniformly, so many amide, ester, urethane and carbonate
  bonds between repeat units came out cis or twisted, which MD at room
  temperature does not undo (a barrier of about 20 kcal/mol). With rigid
  repeat units (as in 2.1.0; 8 chains of 30 units), the junctions more
  than 90 deg from trans were 52% for nylon-6 and BDO/HDI polyurethane,
  36% for bisphenol-A polycarbonate, 35% for an aramid, 21% for
  polylactide and 19% for PET, and 37% of polyacetylene's junctions were
  far from s-trans. Each junction is now classified on the whole chain
  molecule: amide, ester, urethane, carbonate and thioester junctions are
  trans (180 +- 8 deg), junctions between two double bonds s-trans
  (+- 10 deg), sp3-sp3 junctions take rotational isomeric states (trans
  1/2, gauche+/- 1/4 each, +- 10 deg), all others stay uniform. The same
  chains now have every planar junction within 30 deg of trans and grow
  without retries. The distributions are stored per chain in
  `geometry.json` (`junction_torsions`, with their reference atoms) and
  in the stage-2 chain file, and MC growth (with its look-ahead),
  deterministic placement (most likely torsion first) and in-box regrowth
  draw from them. A pilot check grows chains of each repeat unit with the
  rotational isomeric states and with uniform torsions; where the states
  do worse (PMMA, whose bulky alpha substituents shift its real states),
  that unit's junctions stay uniform. `AutoPoly.mc.JunctionTorsion` is the
  distribution; `pipeline.geometry.bond_kind` / `classify_junction` the
  classification.
- **In-box regrowth samples the backbone conformers of the repeat units**
  (output change for chains that atom-level packing regrows) — a regrown
  chain kept the conformer each repeat unit had in stage 1 and drew only
  the junction torsions, so with trans amide and ester junctions a chain
  of rigid-looking units could hardly change shape. Each regrown unit now
  draws a conformer from its library with every junction torsion, as
  chain growth does, and the regrown chain class instantiates and imports
  that conformer's class (`<unit>_c<k>[_T1]`, same atoms, types and
  charges). Stage 2 therefore writes an `.lt` file for every conformer of
  a repeat unit that a chain uses (up to 64 and their mirror images, more
  with position-specific types: 280-370 files, 4-11 MB, for a nylon-6 or
  polyurethane build), and the chain file lists them (`alternatives`).
  Forced regrowth of nine polymers (3 chains of 12
  units; OPLS-AA, GAFF2, OpenFF) switched 15-30 of the 36 units to another
  conformer, and every system ran in LAMMPS.
- **Repeat units are embedded with their neighbours as caps** (output
  change for every MC-grown or deterministically placed polymer with more
  than one repeat unit) — each fragment was embedded and relaxed with a
  methyl group on every cut bond, and the open valence (the direction of
  the bond to the next repeat unit) came from it. So the junction angle
  was that of a methyl neighbour: Si-O-Si was 119 deg in PDMS (C-O-Si;
  real and MMFF94 Si-O-Si about 142 deg), an amide N was a pyramidal
  amine N with C-N-C 113 deg instead of 121-123 deg, and the CH2 of a
  vinyl polymer had the angle of a CH2 next to a methyl group, not next to
  a substituted carbon. In PDMS this also made the internal Si-O torsions
  trans in only 20% of the units against 67% at the junctions, and in
  polystyrene gauche junctions clashed with the phenyl rings (85% of the
  junctions trans, C(n) 12.6 against the real 9.5). Now the cap is the
  atom across the cut bond in the chain with its other heavy neighbours
  over non-ring bonds, each saturated with hydrogens (an ethyl group for a
  polyethylene CH2, a tert-butyl group for the quaternary carbon of PMMA,
  an acetyl group for a carbonyl carbon, SiMe2OH, a vinyl group in a
  polyene; a phenyl substituent becomes a methyl group); a methyl group is
  still used where MMFF94 has no parameters for the capped fragment.
  Si-O-Si is now 142 deg, the nylon-6 junction C-N-C 122 deg, the aramid
  one 127 deg, the CH2 angle 117 deg in polystyrene and 122 deg in PMMA
  (as in the real polymer); polystyrene junctions are 58% trans (C 7.2),
  and PMMA keeps its backbone conformer library (it used to stay rigid).
  Identical fragments with different neighbours (in copolymers) are
  embedded separately.
- **MC chain growth tests atoms, not monomer spheres** (output change for
  MC-grown chains of long or bulky repeat units: polyurethanes,
  polyesters, polycarbonates, polystyrene, PMMA, ...) — besides the
  atom-level overlap test, every junction trial was rejected when a sphere
  around the new repeat unit (its C, N, O and S atoms) overlapped the
  sphere of a repeat unit three or more positions back. For a
  polyurethane unit that sphere is about 10 A in radius, so units could
  not approach where no atoms overlap, and chains came out stiffer: C(n)
  at 131 bonds 9.9 with the sphere test, 8.2 without; nylon-6,6 9.4 ->
  8.1, PC 10.3 -> 9.3. The atom-level test (0.65 times the van der Waals
  contact distance, every atom of the chain) is exact and is now the only
  one for repeat units with open-valence data; units without it still use
  the spheres (`mc_intrachain_exclude_neighbors`).
- **Faster MC chain growth** — the torsion-independent part of each
  junction trial (alignment of the new repeat unit to the junction bond,
  reference torsion) is computed once per placement and conformer, and
  templates keep their derived data (junction sites, backbone neighbours,
  radii); the atom-level test finds the exempt pairs without building a
  lookup table. Same chains as before, bit for bit; with the changes
  above, 20 PMMA 30-mers take 28 s instead of 94 s in 2.1.0.
- **`mc_random` packs atoms instead of bounding spheres** (output change
  for every system packed with the default strategy) — `mc_random` placed
  each chain or molecule as a whole bounding sphere in a non-periodic box,
  clear of all other spheres, with a grid fallback, so coils could not
  interpenetrate: in a benchmark of PE, PS, PMMA, nylon-6, PC and
  polyurethane melts (8-10 MC-grown chains, 1350-4820 atoms) it failed
  every box from 0.2 to 0.6 g/cm^3, and its own auto-sized box, with
  "fallback grid is full" (it also crashed with numpy's `high - low < 0`
  for a sphere wider than half the box). It now runs the atom-level
  engine of the nanocomposite strategy (`"nanocomposite_mc"` is the same
  engine under another name): each instance gets a random orientation and
  position in a periodic box, its atoms keep 1.7 A (1.2 A for hydrogen)
  from the atoms of the other instances (minimum image), chains that do
  not fit as rigid bodies are regrown in the box around the others, the
  clearances are verified exactly, and an instance that cannot be placed
  is a `PackingError`, never a fallback to overlapping positions. The
  same benchmark placed 29 of the 30 boxes, in 0.2-4.6 s, without a
  contact (polyurethane at 0.6 g/cm^3 failed with a `PackingError`).
  - The box is sized by mass, at `NanocompositePacking.initial_density`
    (default 0.35 g/cm^3; set it with `packing=NanocompositePacking(...)`),
    unless `box_size`/`box_dims` is given; an explicit `monomer_density`
    only enlarges it, as before (the larger estimate wins; 0.085
    monomers/A^3 is about 4 g/cm^3 for PE). `monomer_density` and
    `mc_max_attempts` of `generate()`/`BoxPacker` now default to None, the
    strategy's default; `on_substrate` keeps 0.085 monomers/A^3 and 10000
    attempts, and an explicit `mc_max_attempts` sets
    `NanocompositePacking.max_attempts`.
  - `subtract=` removes whole instances by their centroid as before;
    `conservative=True` regions now test every atom, wrapped into the box,
    so atoms that cross a periodic boundary are seen where they are.
  - Chains more than twice as wide as the box are placed or regrown
    instead of refused (`nanocomposite_mc` too; not with
    `matrix_placement="rigid"`). Boxes that would need more than 2^27
    collision voxels use coarser voxels (still conservative).
  - `system.data` lists the instances in unit order (`nanocomposite_mc`
    wrote the matrix largest instance first).
  - Hand-made `UnitLibrary` manifests without the stage-2 coordinate files
    cannot be packed by `mc_random` (use `grid`). `compute_auto_box_size`,
    `emit_lt_command` and `unit_role` moved from
    `AutoPoly.packing.random_mc` to `AutoPoly.packing.on_substrate`.
- **Angles without force-field parameters are an error** (OPLS-AA, L-OPLS,
  GAFF, GAFF2, DREIDING, COMPASS): moltemplate leaves such an angle out of
  `system.data`, and AutoPoly only warned, so the structure lost its
  bending term. It now stops with a `WorkflowError` listing the missing
  type combinations with the classes the rules must match (e.g.
  `54-57-712 [CT-CT-CY] x1`); supply them with `extra_parameters` or use
  another force field. Missing dihedrals remain a warning. GAFF/GAFF2 fill
  missing terms from corresponding types first, as before. Under OPLS-AA
  and L-OPLS this refuses, among others, polycarbonate (O-C-O), PPS and
  aryl sulfones (C-S-C), polyacetylene, thiophenes, oxazole, monomeric
  alpha,beta-unsaturated carbonyls (methyl acrylate, crotonaldehyde) and
  PVDF, which 2.1.0 built without those angles.
- **A bond without force-field parameters is reported clearly**: the
  moltemplate failure now names the two atom types and their bond classes
  (e.g. `56 (bond class CT) and 962 (bond class CF)`) instead of
  "Moltemplate execution failed"; other moltemplate errors are passed on
  with their message.

### Fixed

- **OPLS-AA/L-OPLS used tryptophan parameters for terms they have no
  parameters for** (output change for systems with such terms) —
  moltemplate's `oplsaa.lt` names the rules of BOSS class C* `C£` but kept
  `C**` as their glob, which matches every carbon class although no atom
  type has class C*. These 38 rules were copied into the parameter subset
  whenever a carbon matched, and won where no later rule matched: PVDF's
  CH2-CF2 bond got the tryptophan C*-CT bond (317 kcal/mol/A^2, 1.495 A)
  and its CF-CT-H angles C*-CT-HC ones; the CT-CT-CY angles of
  poly(vinylcyclopropane) and some torsions of PAN (at the nitrile), NMP
  and methylcyclopropane/-butane also took C* parameters. They are now
  left out: such
  terms are reported as missing (see Changed) instead of silently taking
  unrelated parameters.

- **Bead-spring rings and tadpoles usually failed to close and fell back
  to overlapping geometric placement** (output change for bead-spring SAW
  configurations of rings and other cyclic architectures, and of any
  chain whose growth had to backtrack) — the growing arc of a cycle was a
  free random walk, so its last bead was often out of reach of the bead
  it had to bond to, and backtracking reset its depth after every placed
  bead, so it only ever re-drew the last bead. Per attempt (200 seeds),
  an 8-bead ring closed in 52% of the attempts, a 20-bead ring in 11%, a
  60-bead ring in 3%, and 20 rings of 20 beads in a 12 sigma box or 5
  tadpoles of 40+10 beads never; after the retries, `generate()` logged
  "SAW failed, falling back to geometric placement" and wrote a
  configuration with overlaps. Ring growth now keeps each bead within
  reach of the closure (at most as many bond lengths as bonds remain),
  and the backtracking depth keeps growing until the chain gets past the
  bead that failed: all these cases close in 198-200 of 200 attempts, in
  0.002-0.7 s instead of 0.4-1.6 s. Dense linear melts also succeed more
  often (30 chains of 50 beads at 0.7 beads/sigma^3: 13/20 -> 19/20
  attempts, 3x faster). This also fixes the intermittently failing
  tadpole test.
- **Repeat units with both `[*]` on one atom failed deep in stage 1**
  (`[*]C[*]`, `[*][Si]([*])(C)C`: "Could not find atoms for map numbers
  100, 101") — the chain builder marks each junction atom with a single
  map number, so one atom cannot carry both junctions. `Polymer` now
  rejects such a middle monomer with a `ValidationError` that says to
  write two repeat units as one (`[*]CC[*]` for `[*]C[*]`).
- **Chains regrown in the box had bond angles bent by up to 35 deg at
  their junctions** (output change for chains that atom-level packing
  regrows, about half of the chains of a melt at 0.35 g/cm^3, and for
  chains grafted to nanoparticles) — every regrown monomer was tilted at
  its junction atom by a random angle of up to 35 deg (15 deg for the
  first monomer of a graft), drawn uniformly in solid angle, so most
  tilts were large: in 12 regrown PE 30-mers the C-C-C angles spread
  5.2 deg around 113.4 deg (82-146 deg). The tilt is now thermal first (a
  2D Gaussian of 4 deg per component, at most 12 deg, about the spread
  of a C-C-C angle at 300 K); only a monomer that fits at no thermal
  tilt is tried at up to 20 and then 35 deg. The same chains: spread
  1.7 deg (96-126 deg), 5 of 348 junctions above 12 deg, packing time
  unchanged. The packing report lists the junction tilts
  (`regrowth_tilt_deg`).
- **Regrown chains had nearly linear junctions at one-bond connection
  atoms** (output change for `nanocomposite_mc` chains that are regrown in
  the box, and for chains grafted to nanoparticles) — in-box regrowth
  estimated each junction direction itself, and for a connection atom
  with a single bond in its monomer (the ether O of PEO, PET, PC or PSU,
  the S of PPS) it took the clearest direction, which made C-O-C
  ~178 deg at every junction. Regrowth now uses the open valence that
  stage 1 records from the relaxed capped fragment (`open_valence` in
  `geometry.json`, carried into the chain templates): 100-120 deg. The
  estimate remains for geometry written without that record.
- **Ring polymers were not closed: junction bonds 2.5-3.5 A, and most
  rings overlapped themselves** (output change for every `topology="ring"`
  chain) — stage 1 put the monomers on a circle of radius
  `offset * n / (2 pi)`, ignoring their connection atoms. Junction bonds
  came out 2.5-3.5 A long, with C-C-C angles of 171 deg in polyethylene
  and 37-86 deg in nylon-6. Polystyrene, PMMA, nylon-6, PET, PC and
  polyurethane rings of 3-20 units had atoms 0.14-0.75 A apart, and
  stage 3 refused them ("placed chain(s) still self-overlap"). A 12-unit
  polyethylene ring started LAMMPS at 16,000 kcal/mol per three chains.
  Whether the 3-unit polyethylene ring of `test_ring_polymer_end_to_end`
  passed depended on its random tacticity pattern (global `random`), so
  the test passed in the full suite and failed alone. Rings are now
  closed (`mc.chain_growth.ring_transforms`). The connection atoms start
  on a crown polygon whose edges are the monomer chords and the
  junction bonds at their covalent lengths. Each monomer is spun to point
  its open valences along the junction bonds without overlaps, and the
  ring is then relaxed monomer by monomer. All those rings now pass
  stage 3 and run in LAMMPS. Junction bonds are within 0.15 A of their
  covalent length, and polyethylene junction angles are 106-116 deg. The same polyethylene
  system starts at 430 kcal/mol. Rings are rigid in the box, so large
  rings need a dilute start: 12-unit nylon-6, PET and polyurethane rings
  pack at `initial_density=0.1`. Variants without open-valence data keep
  the circle.
- **The ring examples in the docs did not validate**: "Complement SMILES"
  and "Troubleshooting" showed `sequence=["[*]CC[*]"] * 50`, which
  `Polymer` rejects (the first and last units need one wildcard). A ring
  is written like a linear chain, and every position is built from the
  middle unit; the examples now say so.

## [2.1.0] - 2026-12-23

AutoPoly 2.1 adds polymer nanocomposites, crystalline silica substrates and
films on substrates, the Reactor (`fix bond/react` preparation), bead-spring
architectures and mixtures, and charge-method and typing options, and it
fixes force-field typing, parameters, charges and chain geometry across
every atomistic force field. No public API was removed or renamed: 2.0
scripts run unchanged, and version-1 `geometry.json`/`units.json` files are
still read.

### Changes to results

Systems built with 2.1 are **not numerically comparable** to systems built
with 2.0.0, even from the same inputs and `rng_seed`. Rebuild systems
rather than mixing versions within one study. The entries below give the
details.

- **Charges:** every chain and molecule is now exactly neutral (or at its
  formal charge), to 1e-4 e. DREIDING charges are Gasteiger by default
  (they were all zero). COMPASS bond-increment charges are written to
  `system.data` (COMPASS systems ran uncharged).
- **Atom types:**
  - The OPLS-AA, L-OPLS, COMPASS and DREIDING typing tables are
    regenerated; DREIDING now uses explicit-H types.
  - GAFF/GAFF2 types follow antechamber.
  - Types that depend on the neighbouring monomer (PET, PC, PU,
    polyacetylene, ...) are assigned per chain position.
- **Parameters and bonded terms:**
  - GAFF2 parameters are 2.2.30 (were 2.11). `force_field="gaff"` gets
    GAFF parameters (it got GAFF2 ones).
  - GAFF/GAFF2 builds keep the angles and dihedrals between monomers.
  - GAFF/GAFF2 terms without parameters of their own get parmchk2-style
    parameters of corresponding types.
  - OPLS-AA/L-OPLS keep torsions with partial wildcards.
  - The CLAYFF sigma and the DREIDING Cl mass are corrected.
- **Coordinates:** monomers are joined across chemically oriented junction
  bonds from MMFF94-relaxed fragments. Every linear chain's coordinates
  change, MC and deterministic alike, and so do the `run 0` energies.
  A fixed `rng_seed` now reproduces a structure exactly, but not the
  2.0.0 one.
- **Now refused instead of built wrongly:**
  - Atoms with no force-field type raise `AtomTypingError`.
  - Chemistry outside the published COMPASS parameters is refused.
  - Chemistry with no OPLS-AA type is refused.
  - Inorganic filler units with a strategy other than `nanocomposite_mc`
    raise.
  - A `Nanoparticle` passed together with `substrate=` or an incompatible
    `strategy=` raises.

### Added


- **Polymer nanocomposites** (`AutoPoly.nanoparticles`, `AutoPoly.materials`)
  — a `Nanoparticle` passed to `generate()` next to `Polymer`/`Molecule`
  models builds finite inorganic particles in a polymer matrix:
  - *Materials foundation* (`AutoPoly.materials`): `AtomicStructure`
    (elements, positions, bonds, periodic images, cell, roles, surface
    sites, provenance), periodic topology helpers, crystal tables
    (alpha-quartz, beta-cristobalite, corundum, rutile, anatase, fcc Au/Ag,
    graphene; generated tables reproducible with
    `tools/generate_crystal_tables.py`), a material registry with six IDs
    (`sio2`, `al2o3`, `tio2`, `c`, `au`, `ag`), per-material chemistry
    adapters (silica hydroxylation/condensation, oxide bond-valence
    protonation, carbon edge passivation, fcc metal clusters) and a shared
    moltemplate writer (`AutoPoly.exporters.moltemplate`).
  - *Shapes*: crystal-carved spheres (oxides, metals), ASE metal
    polyhedra (cuboctahedron/octahedron/Wulff), graphene sheets, (n, m)
    nanotubes, and imported clusters (`Nanoparticle.from_file`: JSON, PDB
    with CONECT, XYZ with bond perception), validated against the
    material's valence rules.
  - *Inorganic force-field adapters* (registered, versioned): INTERFACE
    FF v1.5 silica, CLAYFF silica and alumina, OPLS-AA aromatic carbon,
    Heinz 2008 12-6 Au/Ag; user adapters via `register_inorganic_ff`.
  - *Explicit cross interactions*: one `pair_coeff i j` per
    organic-inorganic (and inorganic-inorganic) type pair appended to
    `system.in.settings`, with the combining rule each parameter set was
    fitted with and the host's pair sub-style; `ff_compatibility.json` /
    `.md` report per build.
  - *Qualification matrix* (`AutoPoly.materials.qualification`): MD
    export only for exact qualified combinations (material, phase,
    geometry, surface, inorganic FF, polymer FF, motion, linker), each
    backed by a LAMMPS smoke test; `md_ready` is derived per material,
    never declared. TiO2 is geometry-only. `allow_unqualified=True`
    records user-qualified builds.
  - *`nanocomposite_mc` packing* (`NanocompositePacking`): fillers first
    with periodic atom-level gaps, then the matrix (rigid pre-grown
    conformations, regrown in the box around obstacles when they do not
    fit), conservative voxel occupancy plus an exact minimum-image
    verification; never falls back to overlapping positions. The report
    records minimum distances, box sizing and loading.
  - *Grafted chains* (`Grafting`): silyl-ether grafting onto silica
    silanols at a target density, anchored growth around the core,
    charge-conserving grafted-O type, linkage bonded terms read from the
    bundled `oplsaa.lt` by OPLS bonded class.
  - *Run template*: `in.run` with fillers held during minimization, one
    rigid body per particle (`fix rigid/nvt molecule`) or frozen
    particles, matrix NVT with a matrix-only temperature, optional
    compression stage; `system.in.groups` with per-instance, per-species
    and per-motion groups. `AutoPoly.pipeline.smoke.run_smoke()` runs a
    short LAMMPS health check of any project.
  - Docs: `guides/nanocomposites.md`, reference page; examples
    `example_silica_nanoparticle.py`, `example_pmma_silica_nanocomposite.py`,
    `example_silica_grafted_polymer.py`, `example_alumina_pmma.py`,
    `example_titania_polymer.py`, `example_graphene_polymer.py`,
    `example_au_polymer.py`.
- **Coarse-grained fillers for the bead-spring backend** —
  `BeadSpringSystem.add_filler(CGFiller(...))`: rigid or frozen spheres
  of LJ beads (solid FCC or surface shell) placed before the chains, which
  grow around them by SAW with periodic overlap checks; both backends
  write one molecule per filler and the run script integrates rigid
  fillers with `fix rigid/nvt molecule`. `set_pair_coeff()` overrides a
  bead-pair interaction (optionally with its own cutoff), e.g. an
  attractive polymer-filler pair in a WCA melt. `saw_generate_graphs`
  gains an optional `obstacles=` argument (default unchanged). Example:
  `example_cg_nanocomposite.py`.
- **Golden equivalence tests** for the built-in silica substrates
  (`tests/golden/`): geometry, topology, typed coefficients, generated
  files and LAMMPS energies are compared with the pre-refactoring
  reference.

- **LAMMPS run script for substrate systems** — `generate()` with
  `substrate=` now writes a ready-to-run `in.run` (frozen slab via
  `fix setforce`, film NVT 300 K with a film-only temperature compute,
  so the logged temperature is not biased by the frozen slab).
- **Early film-density warning** — the `on_substrate` strategy warns at
  placement time when the film units' bounding-sphere volume exceeds
  30% of the film region (whole-chain MC placement is then likely to
  fail).
- **Regression tests** for the issues exposed by running built
  film-on-substrate systems through LAMMPS.
- **Optional antechamber typing for GAFF/GAFF2** —
  `typer_options={"typing_backend": "antechamber"}` (in `generate()` or
  `UnitTyper`) takes the atom types from an AmberTools antechamber the user
  installed (`antechamber` option, then `$AMBERHOME/bin`, then `PATH`).
  AutoPoly ships no AmberTools binaries, and there is no silent fallback
  to the SMARTS table. Charges follow `charge_method` and parameters still
  come from the bundled `.lt` files; types those files do not define are
  rejected. Checked against AmberTools 26.0.
- **Warning for bonded terms without parameters** — after moltemplate,
  the angles and dihedrals implied by the bonds are compared with
  system.data, and any left out because the force field has no rule for
  them are logged with their atom types (table force fields, organic
  atoms only).
- **GAFF typing tools and reference data** — `tools/generate_gaff_fdefn.py`
  generates the GAFF/GAFF2 SMARTS tables from the antechamber rules;
  `tools/make_gaff_reference.py` writes antechamber's types for 152
  polymer-relevant molecules to `tests/data/gaff_reference_types.json`,
  which `tests/unit/test_gaff_typing.py` checks the tables against.

- **Charge methods for GAFF/GAFF2 and DREIDING** —
  `typer_options={"charge_method": "am1bcc"}` (AM1-BCC through the OpenFF
  toolkit; needs AmberTools or OpenEye) or `"nagl"` (OpenFF NAGL, optional
  `"nagl_model"`) replace the default Gasteiger charges; DREIDING also
  accepts `"none"`. OPLS-AA, L-OPLS and COMPASS reject the option: their
  charges are part of the force field.
- **parmchk2-style parameters for GAFF/GAFF2 angles and dihedrals without
  a rule** (output change for systems with such terms) — gaff.dat and
  gaff2.dat leave many torsions to parmchk2's corresponding types, and
  moltemplate silently dropped them: every torsion across a
  cyclopropyl/cyclobutyl-CH bond (`cx-cx-c3-hc`), the ring torsions of
  furan, thiophene and oxazole (`cc-cd-os-cd`, `cd-ss-cd-h4`), the vinyl
  torsions of styrene and acrylonitrile. After moltemplate, each missing
  term gets the parameters of the best-matching rule through parmchk2's
  corresponding types (`PARMCHK.DAT` "CORR"); the rules are written to
  `gaff_corresponding.lt`/`gaff2_corresponding.lt`, moltemplate runs
  again, and a warning lists each term with its source. On the test
  molecules the choices equal AmberTools 26 parmchk2's, except the GAFF2
  furan/thiophene ring torsions, which take GAFF2's cc/cd-swapped ring
  torsion instead of a vinyl-ether one.
- **Typing-table generators** — `tools/generate_opls_fdefn.py` (OPLS-AA
  and L-OPLS tables and charge pickles), `tools/make_opls_reference.py`
  (types and charges of 250 molecules, compared with foyer 1.3.0, in
  `tests/data/opls_reference_types.json`),
  `tools/generate_dreiding_fdefn.py`, `tools/generate_compass_fdefn.py`.

- **Built-in crystalline silica substrates** — `SubstrateSpec` gains a
  third source, `builder=`: a hydroxylated crystalline SiO2 slab is
  generated at pack time (`AutoPoly.surfaces`, following the mBuild
  carve-and-functionalize recipe adapted to crystalline bulk), written
  as a self-contained moltemplate `.lt` class and instantiated once like
  an external slab. Two surfaces are available:
  `builder="alpha_quartz"` — alpha-quartz(0001), geminal Q2 silanols
  (~9.6/nm^2 intrinsic); and `builder="beta_cristobalite"` —
  beta-cristobalite(111), isolated Q3 silanols (~4.5/nm^2, matching the
  Zhuravlev density of amorphous silica). The cleavage plane is chosen
  automatically (fewest broken bonds, full Si coordination); both faces
  are hydroxylated; the lateral box snaps to integer surface cells. The
  slab is self-typed with LJ + charges only (rigid-slab model), with
  built-in INTERFACE FF v1.5 (Emami et al. 2014) and CLAYFF (Cygan et
  al. 2004) tables selected via `slab_ff=`, plus per-role overrides
  (`slab_types`/`slab_charges`/`slab_lj`) and a full `"custom"` mode.
  See the substrates guide, `examples/example_film_on_quartz.py` and
  `examples/example_film_on_cristobalite.py`.

- **Bead-spring architectures (graph core)** — bead-spring chains are now
  built on an explicit graph representation (`BeadArchitecture`: nodes =
  beads, edges = bonds) instead of an implicit linear path, so arbitrary
  topologies are supported uniformly:
  - New module `AutoPoly.models.architectures` with factories `linear`,
    `ring`, `star` (incl. miktoarm/asymmetric arms), `comb`, `graft`
    (explicit graft points / side groups), `tadpole` (ring + tail),
    `dendrimer`, and `custom` (explicit bead + bond lists).
  - `MonomerTemplate` + `BeadArchitecture.from_monomers(...)` for
    explicitly defined multi-bead monomers (backbone bead, side-group
    bead) with named connection points (`head`/`tail`/`side`).
  - Copolymer sequence generators: `block_sequence`,
    `alternating_sequence`, `random_sequence` (seeded, weighted),
    `gradient_sequence`; usable in any sequence slot.
  - `BeadSpringPolymer(..., architecture=...)` accepts any architecture;
    legacy `sequence=`/`topology=` remain fully backward compatible.
  - Branch-aware angles: triplets centered on branch points are included
    by default with their own canonical triplet types (configurable via
    `AngleType`); disable with `include_branch_angles=False`.
  - Graph-based SAW generation (`saw_grow_graph`, `saw_generate_graphs`):
    DFS spanning-tree growth with cycle-closing constraints.
  - Branched MC equilibration: tree-pivot moves across bridge edges
    (`mc_tree_pivot_move`) and segment crankshaft
    (`mc_segment_crankshaft_move`); reptation is linear-only.
- **Bead-spring mixtures** — new `BeadSpringSystem` packs multiple
  species (`(architecture, n_chains)` pairs — e.g. rings + linear +
  combs) into one box and one LAMMPS data file with a shared bead-type
  table.
- **Moltemplate is now the default backend for bead-spring models** —
  new unified `generate()` entry point on `BeadSpringPolymer` and
  `BeadSpringSystem` dispatches to the moltemplate backend by default
  (constructor `backend="moltemplate"`; override per call with
  `generate(backend="direct")` for the lightweight direct writer, e.g.
  very large melts). `generate_moltemplate()` and `generate_data_file()`
  remain available for explicit control.
- **SAW whole-system retries** — `SAWConfig.system_retries` (default 3)
  retries the whole multi-chain SAW generation when a single crowded
  chain fails, instead of immediately falling back to geometric
  placement.
- **Example: bead-spring with side groups** —
  `examples/example_bead_spring_side_groups.py` demonstrates a comb with
  single-bead side groups + branch angles, a graft copolymer with
  oligomeric side chains, a comb built from an explicit
  `MonomerTemplate`, and the moltemplate backend.
- **Moltemplate backend for bead-spring models** — `generate_moltemplate()`
  on both `BeadSpringPolymer` and `BeadSpringSystem` emits
  `bead_spring.lt` (CG force field), `bead_<Type>.lt` monomer objects,
  `chains.lt` (one object per chain at generated coordinates, explicit
  bond list, typed angle list), and `system.lt`, then optionally runs the
  bundled moltemplate to produce `system.data` + `system.in.init/settings`.
- **Reactor** (`AutoPoly.reactor`) — AutoREACTER-style reactive-MD
  preparation for LAMMPS `fix bond/react`:
  - `Reactor(project_dir, monomers=...)` scans the packed monomers for
    reactive functional groups, enumerates step-growth polymerization
    reactions from a built-in reaction-SMARTS library
    (polyesterification, polyamidation, polyurethane formation,
    polyanhydride/polythioester condensation), and builds the full
    `fix bond/react` input set via `reactor.build()`.
  - Writes per-reaction pre/post molecule templates and the superimpose
    map file (including a `_with_delete_ids.map` variant for
    condensation byproducts such as water), typed with the system's force
    field. Numeric types reuse the ids already present in `system.data`
    (by-example matching); genuinely new interactions (cross-monomer bonds,
    rehybridized atoms, byproducts) get fresh ids with coefficients taken
    from the force-field tables into `reactor/system.in.settings.reactor`.
  - Writes a ready-to-run `in.bond_react` reaction-stage script that
    includes `system.in.init/.settings/.charges`, reads `system.data` with
    the extra per-atom topology slots, and thermostats the non-reacting
    group (`statted_grp_REACT`).
  - Stage-level helpers are public: `detect_monomer_roles`,
    `detect_reactions`, `prepare_reactions`, plus `ForceFieldTables` /
    `SystemData` parsers and the `TemplateBuilder`. Custom functional-group
    and reaction libraries are supported.
  - Exported at the top level as `Reactor` / `ReactorResult`; see
    `examples/example_reactor_polyester.py` and `docs/guides/reactor.md`.
- **Physical substrates** — build a polymer/molecule film on top of a
  substrate slab via `generate(..., substrate=SubstrateSpec(...))`:
  - `SubstrateSpec(model=...)` packs a `Molecule`/`Polymer` into a slab of
    given `thickness` at the bottom of the box (`packing="grid"` for an
    ordered slab, `"mc"` for amorphous), with a `gap` to the film region.
    The substrate is typed in-pipeline alongside the film models;
    `UnitSpec.role` ("film"/"substrate") records the partition.
  - `SubstrateSpec(lt_file=..., class_name=...)` instantiates a pre-built
    external surface (e.g. an Au(111) or SiO2 slab) once, centered
    laterally at the slab mid-plane.
  - `count="auto"` derives a `Molecule` substrate's instance count from
    slab volume × `density` (requires explicit lateral `box_dims`).
- **New packing strategy `on_substrate`** (auto-selected when `substrate`
  is passed): z-layered assembly — slab at the bottom, film MC-placed
  above `slab_top + gap`, shared collision detector so film and slab
  never interpenetrate. Box sides are set per axis with
  `box_dims=(lx, ly, lz)` (any element `None` = auto;
  `lz = thickness + gap + film thickness at monomer_density + vacuum`).
- **Subtract (carve regions)** — whole-instance removal after placement,
  no covalent bonds cut: `CutAbove`, `CutBelow`, `Cylinder`, `BoxRegion`
  from `AutoPoly.packing`, passed as `generate(..., subtract=[...])`.
  Each region has `apply_to` ("film"/"substrate"/"all") and an optional
  `conservative=True` sphere-inflated boundary. Supported by the
  `mc_random` and `on_substrate` strategies (e.g. carve a `Cylinder`
  through a bulk melt to build a nanopore); removals are logged.
- `BoxSpec.box_dims` for rectangular (non-cubic) boxes.

### Changed

- **Master random seed for the three-stage pipeline** — `generate(rng_seed=...)`
  now derives independent, stable sub-seeds for conformer embedding, MC
  chain growth, box packing, and built-in slab construction through a
  `SeedPlan`. Explicit `GeometryConfig.conformer_seed`,
  `GeometryConfig.rng_seed`, and `SubstrateSpec.slab_seed` values take
  precedence over the derived ones; seeded MC/geometry runs no longer
  modify NumPy's global RNG state. `grid` remains deterministic.
  Atactic/isotactic tacticity is re-drawn from the master seed too (see
  Fixed).
- **GAFF2 parameters updated to 2.2.30** (Oct 2025; was 2.11 from
  May 2016) — `gaff2.lt` is regenerated from the GAFF2 2.2.30 `gaff2.dat`.
  GAFF2 systems get the new parameter values. (Contributed in #8.)
- **Atoms with no force-field type now stop stage 2** — `SMARTSTyper`
  raises `AtomTypingError` listing the untyped atoms (`strict=False` only
  logs them), and `UnitTyper` no longer writes an element placeholder
  such as `@atom:h`. Before, the placeholder failed later in moltemplate
  ("No bond types defined") or, for GAFF, was a valid but wrong type
  (`@atom:c` is the carbonyl carbon) that went through silently.
- **Built-in silica slabs go through the materials foundation** —
  `SubstrateSpec(builder=...)` slabs are recorded as stage-1 inorganic
  entries in `geometry.json` and typed in stage 2 by the registered
  silica adapters (`AutoPoly.surfaces` is now a compatibility facade over
  `AutoPoly.materials`). Calls, geometry, topology and charges are
  unchanged (golden tests); see the CLAYFF fix below for the one
  intentional parameter change.
- **Manifest formats v2** — `units.json` (format 2) adds the `inorganic`
  kind, `filler`/`graft` roles, motion, material provenance and particle
  envelopes; `geometry.json` (format 2) adds an `inorganic` section and is
  still written as version 1 when there is none. Version-1 files are
  read unchanged.
- **Strategy checks** — `mc_random`, `grid` and `on_substrate` refuse
  inorganic filler units with a pointer to `nanocomposite_mc`; passing a
  `Nanoparticle` together with an incompatible `strategy=` or with
  `substrate=` raises instead of silently ignoring one of them.
  `UnitLibrary.total_particle_count` counts organic units only.

- **Written partial charges sum exactly to the formal charge** (output
  change for every SMARTS force field) — each chain's charges are shifted
  uniformly per chain composition and rounded to 1e-4 e with the
  largest-remainder method, so every chain and molecule in system.data is
  exactly neutral (or at its formal charge). Before, a chain carried the
  rounding error of all its atoms, plus, for OPLS-AA, the excess of type
  combinations that are not group-neutral. A shift above 0.01 e per
  monomer is logged as a warning. The `pe_on_quartz_gaff` golden changes
  in the 4th decimal of its H charges.
- **DREIDING charges are Gasteiger by default** (output change for
  DREIDING) — they were all zero; `charge_method="none"` keeps that.
- **COMPASS charges are written to system.data** (output change for
  COMPASS) — the bond-increment charges are computed per atom from the
  increments in `compass_published.lt` during typing. moltemplate wrote
  them ("Data Charge By Bond") only to system.in.charges, which the
  generated run scripts do not read, so COMPASS systems ran uncharged.
- **system.in.charges** — for OPLS-AA/L-OPLS it keeps moltemplate's
  per-type `set type` lines only when they agree with system.data;
  otherwise, and for COMPASS, it holds a note. The per-atom charges in
  system.data are the ones to use.
- **OPLS-AA typing table regenerated** (output change for OPLS-AA) —
  `opls_lt_2024.fdefn` (525 rules, first match wins) is written by
  `tools/generate_opls_fdefn.py`; every rule names the oplsaa.lt type
  whose description matches the chemistry, with the OPLS/2020 types for
  hydrocarbons. Added: water (TIP3P), ammonia, amines and ammonium,
  azines, imidazoles, pyrrole, furan, oxazole, nitro, nitriles,
  sulfoxides, sulfones, sulfonamides, thiols/sulfides/disulfides,
  haloalkanes, PVDF/PTFE, silanes, silanols, silyl ethers, carbonates,
  imides, ureas, anhydrides. Fixed types: carboxylic acid C=O, alcohol
  alpha H, ester alkoxy C/H and acyl alpha H, phenyl ester ipso C/O,
  CH3I, PVC CH, DMSO, nitrile alpha C/H, tertiary and N-aryl amides,
  diaryl ethers. Every reference molecule typed without analog rules
  (flagged `ANALOG` in the table, e.g. thiophene) is exactly neutral;
  chemistry with no OPLS-AA type raises `AtomTypingError` (e.g. phosphate
  esters).
- **COMPASS typing table regenerated** (output change for COMPASS) —
  generated by `tools/generate_compass_fdefn.py` following the .frc
  templates (c4o/c41o/c43o, si4 vs si4c, P(III) excluded); adds nitrate
  esters, azides, phosphazenes, aromatic imide carbons and gases.
  Chemistry without bond and angle parameters in `compass_published.lt`
  is now refused instead of being built with terms missing:
  PMMA/acrylates, PET/benzoates, N-alkyl amides, acids, water, silanols.

### Fixed

- **`force_field="gaff"` used GAFF2 parameters** (output change for
  GAFF) — the GAFF parameter subset was cut from `gaff2.lt`; it now comes
  from `gaff.lt`. The `pe_on_quartz_gaff` golden settings change only in
  their pair/bond/angle/dihedral coefficients. (Contributed in #8.)
- **GAFF/GAFF2 atom types did not match antechamber** (output change for
  GAFF and GAFF2) — the hand-written SMARTS table disagreed with
  antechamber (AmberTools 26.0) on 3529 of 25963 atoms (582 of 976
  molecules, FreeSolv and MiniDrugBank) for GAFF and 4598 for GAFF2. Main
  errors: aromatic H typed `h4` instead of `ha`; H on C next to S typed
  `hc` instead of `h1`; amide N typed `n3`; S=O, N=O and P=O oxygens left
  untyped; `ce`/`cf`/`c2` mixed up in conjugated chains; pyridine-type
  carbons typed `cd`; wrong `h2`/`h3` counts. The tables are now generated
  from the antechamber rules (`tools/generate_gaff_fdefn.py`) with
  antechamber's pairing of conjugated types (cc/cd, ce/cf, cp/cq, nc/nd,
  ...) and planar-ring handling done in `SMARTSTyper`. They disagree on 33
  of the 25963 atoms (7 unusual molecules, e.g. a cumulene). GAFF2 has
  its own table with the GAFF2-only types (`c5`, `c6`, `cs`, `ns`, `nt`,
  `nu`, `nv`, `nx`-`nz`, `n+`, `n5`-`n9`). Deliberate difference: water
  stays `ow`/`hw`. Molecules that were already typed right (e.g. PE)
  are unchanged.
- **GAFF/GAFF2 builds left out angles and dihedrals between monomers**
  (output change for every GAFF/GAFF2 polymer) — the parameter subset
  kept only the angle/dihedral rules seen inside single monomer files, so
  moltemplate silently created no term for combinations that only occur
  across a monomer junction, and fell back to generic torsions where the
  specific one was dropped. Examples: every backbone c3-c3-c3 angle of
  PE was missing and its c3-c3-c3-c3 torsions used the generic
  X-c3-c3-X term instead of GAFF's 3-term c3-c3-c3-c3 series; PEO lacked
  all c3-os-c3 angles and the torsions around them; polybutadiene lacked
  48 of 180 angles and 72 of 232 dihedrals. The subset now keeps every
  rule whose atom types all occur in the system, which assigns exactly
  the same parameters to every bond, angle, dihedral and improper as the
  full `gaff.lt`/`gaff2.lt` (checked term by term for 8 polymers, both
  force fields). The `pe_on_quartz_gaff` golden is re-recorded: one new
  angle type (8 angles) and the specific c3/hc torsions; atoms, charges,
  coordinates, bonds, and pair/bond coefficients are unchanged. Its
  recorded energies were also stale (from `gaff2.lt` parameters) and are
  recomputed.
- **GAFF/GAFF2 types without parameters of their own** (output change
  for systems with these types) — AmberTools gives types such as the
  GAFF2 amide N-H (`ns`), ring sp3 carbons (`c5`, `c6`) and amine N
  (`n7`, `n8`) their missing parameters with parmchk2, from an equivalent
  type (`ns` -> `n`, `c6` -> `c3`, ...; the "EQUA" list of
  `PARMCHK.DAT`). AutoPoly has no parmchk2 step, so these terms were
  dropped: with GAFF2, nylon-6 lost all 48 amide torsions (of 434
  dihedrals) and half its impropers, and poly(vinylcyclohexane) 504 of
  630 dihedrals. The parameter subset now adds copies of the equivalent
  type's rules ahead of the file's own rules, so parameters the file
  defines for the type still win; these systems are now complete.
- **LAMMPS rejected systems with unused improper rules** — when
  system.data has no impropers, the hybrid `improper_style` was set to
  `none` but the `improper_coeff` lines stayed in system.in.settings
  ("Improper_coeff command before improper_style is defined"). They are
  now commented out (same for bonds/angles/dihedrals).
- **Atom types that depend on the neighbouring monomer were copied from
  one chain position** (output change for chains whose monomers are typed
  differently at different positions) — a monomer variant file carries
  the types of the first chain position with its chemistry, next to the
  head group, and is reused at every position with that chemistry. In a
  PET chain `["C[*]", "[*]OCCOC(=O)c1ccc(cc1)C(=O)[*]", ...]` under
  OPLS-AA, the first repeat unit's O is bonded to the methyl head, so
  every ester O-CH2 of the chain got dialkyl-ether types (180/182/185
  instead of 467/490/469), so its units were not neutral. Polyurethane
  got the same ether types, and the aryl ethers of polycarbonate and
  polysulfone-type chains got anisole types (179/199) instead of
  carbonate (773/472) or diphenyl-ether (177) types. GAFF's paired types alternate
  along a conjugated backbone (polyacetylene's monomers alternate ce=cf
  and cf=ce; DREIDING's `_b2` bond-order types likewise), so every
  junction single bond got double-bond parameters. Each chain position
  is now matched onto its variant, and positions whose types differ get
  their own variant file `<name>_p<pos>.lt` with their own types and
  charges (the OpenFF path already split variants this way).
- **L-OPLS (`force_field="lopls"`) could not build any system** — the
  parameter subset read `loplsaa.lt` with integer atom types, so every
  L type (54L, 60LCH3, ...) was dropped and moltemplate stopped even for
  PE; the L-OPLS typing table was a stale copy of an older OPLS table.
  L-OPLS is now the OPLS-AA table with L-OPLS rules first (sp3 C/H of
  all-alkane segments, isolated alkenes, alcohols and diols, alkyl
  esters), and its parameters are the OPLS-AA subset followed by the used
  part of `loplsaa.lt`, whose rules take precedence. Charges are the
  L-OPLS values (the "In Charges" block of `loplsaa.lt` lists the diol O
  under 227L and the uracil C6 under 381L).
- **OPLS-AA/L-OPLS dropped torsions with partial wildcards** (output
  change for OPLS-AA and L-OPLS) — the parameter subset compared each
  bonded rule's classes exactly, so rules with wildcards such as `C?`
  never matched: every ether (THF, PEO, ...) lost its HC-CT-OS-C torsion,
  which moltemplate silently left out. The subset now matches rules the
  way moltemplate does. Other systems get the same parameters on every
  term but may define unused coefficient types, which renumbers the used
  ones; the golden test now compares bonded terms by their coefficients.
- **`ff_modify_dihedral` had no effect** — the OPLS-AA alkyl-dihedral
  rewrite looked for atom types 80-82 of an older OPLS file and never
  matched the bundled oplsaa.lt. It is removed and the argument is
  ignored. Its default coefficients are the L-OPLS CTL-CTL-CTL-CTL
  torsion, which `force_field="lopls"` now applies.
- **COMPASS builds failed in LAMMPS** (output change for COMPASS) — the
  parameter subset declared every `replace{}` type whose line mentioned a
  used type (a PE system also declared c41o, c43, c44, h1o, ...), but
  wrote masses only for the used types, so LAMMPS stopped with "Invalid
  format in Masses section"; it also dropped wildcard dihedral/improper
  definitions such as `X~c4~c4~X`. It now declares exactly the used types
  and keeps every definition whose patterns match them.
- **DREIDING builds failed in LAMMPS and used united-atom types** (output
  change for DREIDING) — explicit-H molecules were typed C_33/C_32/C_31/
  C_R1 (implicit-H masses and LJ), carbonyl C=O got single-bond terms,
  sulfoxides and sulfones were untypable, the subset writer dropped every
  angle and H-bond rule with a leading wildcard and created mass-less
  types ("Invalid format in Masses section"), and the lj/cut/coul/long
  sub-style was stripped under hybrid/overlay ("Expected hybrid
  sub-style"). The table is now generated
  (`tools/generate_dreiding_fdefn.py`) with the explicit-H types of
  dreiding.lt, `_hd`/`_ha` donors/acceptors and `_b1`/`_b2` bond-order
  variants; hbond/dreiding/lj terms are written for donors and acceptors,
  with I <= J (LAMMPS swaps I > J but keeps the donor flag).
- **dreiding.lt Cl mass was 34.45** (output change for DREIDING with Cl)
  — now 35.453.
- **SMARTS typing dropped matches on long chains** (output change for
  chains of roughly 900+ atoms, all SMARTS force fields) — typing went
  through RDKit's feature factory, which stops at 1000 matches per
  pattern and per recursive SMARTS, so some atoms silently got a
  lower-priority type or none. Examples: C300H602 with GAFF, 200 H typed
  `ha` instead of `hc` (LOPLS: 92 atoms wrong); PEO (2103 atoms), about
  200 atoms untyped in every force field; PS (1605 atoms), 100 untyped
  OPLS-AA atoms. `SMARTSTyper` now matches the same patterns without
  limits; on 1130 small molecules the types are identical to before in
  all six SMARTS force fields, and typing a 1605-atom chain takes
  ~0.01 s instead of 20-80 s.
- **OPLS-AA amide N-alkyl hydrogen typing** — hydrogens on sp3 carbons adjacent to amide, imide, urea, or carbamate nitrogen fell back to the invalid element placeholder `@atom:h`. They now get OPLS-AA types (HC 60, or 1042 on tertiary amides; see the regenerated OPLS-AA table under Changed), which restores polyurethane/urea segment typing without adding force-field parameters.
- **CLAYFF sigma** — CLAYFF publishes the well-minimum distance R0;
  the built-in table converted R0 to sigma twice, so CLAYFF Si/O sigmas
  were 2^(1/6) too small (e.g. Si 2.942 instead of 3.302 A, O 2.820
  instead of 3.166 A). Slabs built with `slab_ff="clayff"` now carry the
  published values; only these sigmas and the resulting LJ energies
  change (checked by the golden tests). INTERFACE FF is unaffected.
- **Bead-spring moltemplate backend: `in.polymer` did not run** — it read
  `system.data` before `include system.in.init`, so LAMMPS aborted with
  "No bonds allowed with this atom style"; the init file is now included
  first.
- **Chain regrowth junction geometry** — the open valence of a template
  connection atom now uses the vacant tetrahedral/trigonal site (minus
  the sum of its bond vectors), falling back to the clearest direction
  only for flattened fragment conformers; the clearance-only criterion
  gave ~95 degree backbone angles for PMMA and made in-box regrowth fail
  in most attempts.
- **Collinear and folded-back junctions between monomers** (output
  change: stage-1 coordinates change for every linear polymer chain, MC
  and deterministic) — monomer fragments were embedded after their `[*]`
  dummies were removed, so connection atoms came out flattened and
  nothing recorded where the cut bond pointed. Deterministic placement
  then lined the monomers up along x with a fixed gap (C-C-C 151-180 deg
  at every junction, 2.0 A junction bonds, 3.1 A C-N in nylon-6); MC
  growth made the new monomer's connection axis collinear with the
  junction bond (180 deg) and bent the previous one by a sampled
  "deflection" (`mc_bond_angle_min/max`, not a bond angle; C-C-C down to
  30 deg), with overlapping atoms. The `pe_on_quartz_gaff` golden had
  `edihed` 1.9e25 and `eangle` 1017 kcal/mol; 3-chain DOP-10 builds of
  PE, PS, PMMA, PEO and nylon-6 reached `edihed` 2.5e28 (GAFF) and
  `evdwl` 4e13. Fragments are now embedded with every open valence capped
  by a methyl group (8 ETKDG conformers, each relaxed with MMFF94 -- UFF
  where MMFF94 has no parameters -- since raw ETKDG bond angles scatter
  by several degrees and with the RDKit version: C-C-C and C-O-C 104-118
  deg, 124 deg at a PEO junction under RDKit 2026.09; backbone torsions anti where
  that leaves no atoms of the monomer overlapping and otherwise the
  nearest torsion that does, keeping an overlap-free conformer whose
  copies join best; forcing every torsion anti put a ring H 0.5 A from a
  methyl H in bisphenol-A polycarbonate); the cap directions are written
  to `geometry.json` as `open_valence`. Both placement modes join
  monomers across a bond of covalent length along these directions
  (junction angles from the embedded geometry, ~tetrahedral for sp3) and
  choose only the junction torsion: trans first, then the other
  staggered values and a 5 deg grid (deterministic; PMMA's neighbouring
  ester groups clash at every staggered value) or uniform random (MC),
  with an atom-level van der Waals overlap test and backtracking. With MC growth a vinyl-type monomer gets one 150 deg
  backbone torsion, since an all-anti two-atom backbone keeps consecutive
  junction bonds parallel (straight crankshaft chains). The same builds
  now have every heavy-atom angle within 107.5-125.0 deg, no atom pair
  (beyond 1-3) closer than 1.57 A and `run 0` `ebond` 2-250, `eangle`
  7-126, `edihed` -23-367 kcal/mol (GAFF and OPLS-AA; without the MMFF94
  relaxation `ebond` 50-333 and `eangle` 53-199); DOP-60 MC chains grow
  without deterministic fallback. Also fixed:
  `rotation_matrix_to_axis_angle` returned a coordinate axis for 180 deg
  rotations, and the MC growth box is sized from the chain's maximum
  reach (realistic chains left the old box). Ring topologies keep their
  circular placement. Both golden film-on-substrate pipelines are
  re-recorded (RDKit 2024.09.6; the per-stage seeds of #8 had already
  changed their film coordinates): film coordinates and `run 0` energies
  change (`pe_on_quartz_gaff`: `edihed` 1.9e25 -> 2.5, `eangle` 1017 ->
  0.8, `ebond` 141 -> 0.8, `evdwl` 2487 -> -355 kcal/mol), slab
  coordinates, types and topology do not, and
  `pe_on_cristobalite_oplsaa_clayff` now stores the corrected CLAYFF
  sigmas directly. (`pe_on_quartz_gaff` also carries the exact charge
  neutralization under Changed: 8 H charges +1e-4 e.)
- **Same `rng_seed`, different structure** (output change for seeded
  runs with atactic or isotactic polymers) — `generate(rng_seed=...)`
  did not reproduce `geometry.json`/`system.data` between runs: MC chain
  growth drew from the unseeded global NumPy stream (fixed by the master
  seed above, #8), and atactic choices and the isotactic chirality were
  drawn with the unseeded global `random` when the `Polymer` was
  constructed. Seeded runs now re-draw them on copies of the models from
  a fifth `SeedPlan` stream, `tacticity` (appended, so the other
  sub-seeds are unchanged; the caller's `Polymer` keeps its own draw).
  Polymer substrates re-sequenced for a count override use the same
  stream, and grafted chains draw from `Grafting.seed`. A fixed seed now
  gives byte-identical files across processes with different
  `PYTHONHASHSEED`.
- **Head fragments with one heavy atom were bonded through a hydrogen**
  — stage 2 bonds the second Data Atoms line of a chain's first variant
  to the next monomer, and for a head such as `C[*]` that line was a
  hydrogen, so moltemplate stopped with "No bond types defined" (PET-,
  PC-, PU- and PSU-like sequences with a methyl head). A hydrogen now
  takes the placeholder first line and the connection carbon is second.
  Heads with two or more heavy atoms are unchanged.
- **Unclear cross-rule wording** in `ff_compatibility.md`.
- **Spurious intra-slab nonbonded interactions** — built substrate
  slabs now emit their Si-O/O-H bond topology with zero-force-coefficient
  bond terms, so `special_bonds` excludes intra-slab 1-2/1-3/1-4
  nonbonded interactions (bonded O-H pairs at 0.945 A previously
  contributed ~1e7 kcal/mol of spurious LJ/Coulomb energy). The
  `pair_coeff`/`bond_coeff` lines automatically carry the sub-style
  required by the film force field's hybrid pair/bond styles.
- **LAMMPS crash on unused hybrid styles** — `system.in.init` is
  patched after moltemplate: hybrid bond/angle/dihedral/improper styles
  with zero records in `system.data` are replaced with their `none`
  form (e.g. `improper_style hybrid cvff` for polyethylene).
- **Silent instance stacking in placement fallbacks** — both the
  `mc_random` and `on_substrate` fallback grids now raise
  `ValidationError` when full instead of placing instances on identical
  coordinates (produced atom clashes in the data file). Note: several
  pre-existing tests had unknowingly relied on the silent stacking.
- **`mc_random` ignored `box_dims`** — explicit per-axis boxes are now
  honored (per-axis auto-size for unspecified axes), as documented on
  `BoxSpec`.

## [2.0.0] - 2026-07-30

AutoPoly 2.0 is a ground-up rearchitecture of the generation pipeline. It is a
**breaking release**: the `Polymerization` class, the agent/CLI surface, and
loose monomer inputs are gone. See the migration guide below.

### Breaking changes

| 1.x | 2.0 | Notes |
|---|---|---|
| `Polymerization(name=..., system=..., model=..., force_field=...)` | `generate(system, name, models, force_field=...)` | One-shot function composing the three pipeline stages; returns a `PlacementResult` |
| `Polymerization(..., run=False)` then manual method calls | `GeometryBuilder` → `UnitTyper` → `BoxPacker` | The stages are now public, independently callable APIs |
| `Polymerization(placement_method="mc_random"/"grid")` | `generate(..., strategy="mc_random"/"grid")` | Strategies are pluggable via `register_strategy()` |
| `Polymerization(mc_monomer_density=...)` | `generate(..., monomer_density=...)` | Renamed |
| `Polymerization(mc_bond_angle_min/max=..., mc_intrachain_exclude_neighbors=...)` | `generate(..., geometry_config=GeometryConfig(...))` | Chain-growth parameters live in `GeometryConfig` |
| `Polymer(chain_num=..., sequence=["PE", "PS"], ...)` with monomer **names** | `Polymer(chain_num=..., sequence=["CC[*]", "[*]C=C"], ...)` with **pSMILES** | Sequences must be complement SMILES with explicit wildcards |
| Implicit DOP / sequence cycling | `DOP = len(sequence)`, no cycling | The sequence you pass is the chain you get |
| `AutoPoly.agent`, `AutoPoly.cli`, `AutoPoly.tools` (LangChain agent & CLI) | removed | Library-only package; drive it from Python |
| `from AutoPoly.polymer import Polymer` (flat layout) | `from AutoPoly import Polymer` (unchanged) or `AutoPoly.models.polymer` | Package reorganized into `core/`, `models/`, `monomers/`, `forcefields/`, `pipeline/`, `packing/`, `mc/` subpackages |

### Stricter pSMILES validation

`Polymer` now validates wildcard counts per position at construction time:

- **First monomer:** exactly 1 wildcard (right connection), e.g. `"CC[*]"`
- **Middle monomers:** exactly 2 wildcards, e.g. `"[*]CC[*]"`
- **Last monomer:** exactly 1 wildcard (left connection), e.g. `"[*]CC"`
- **Single-monomer sequence (DOP=1):** 0 wildcards, e.g. `"CC"`

Monomer names such as `"PE"` or `"PS"` are no longer accepted and raise
`ValidationError` with a message identifying the offending position.

### Added

- **Three-stage pipeline**, each stage usable standalone:
  - `GeometryBuilder` (stage 1): force-field-agnostic chain growth → `geometry/geometry.json`
  - `UnitTyper` (stage 2): atom typing → `build/<ff>/*.lt` + `units.json`; type one geometry for multiple force fields without regrowing chains
  - `BoxPacker` (stage 3): packing + moltemplate → `system.data`, `system.in.*`
- `generate()` one-shot convenience function (`AutoPoly.pipeline.workflow`)
- `UnitLibrary` / `UnitSpec` manifest contract between stages 2 and 3
- Pluggable packing strategies: `PlacementStrategy`, `register_strategy()`, `get_strategy()`; built-ins `mc_random` and `grid`
- `GeometryConfig` for MC chain-growth parameters
- GAFF `gaff.lt` now covers the `nu`/`nv` amine-to-aromatic nitrogen types
  (parameters aliased from `nh`), closing a runtime gap where rdlt could
  assign types that moltemplate could not parameterize

### Removed

- `AutoPoly.agent` (LangChain agent), `AutoPoly.cli`, `AutoPoly.tools`
- `Polymerization` class (superseded by `generate()` and the stage APIs)
- Implicit DOP parameter and monomer cycling in `Polymer`

### Migration

**1.x:**

```python
from AutoPoly import System, Polymer, Polymerization

system = System(out="my_polymer")
poly = Polymer(chain_num=4, sequence=["PE"] * 50)
Polymerization(name="pe", system=system, model=[poly], force_field="oplsaa")
```

**2.0:**

```python
from AutoPoly import System, Polymer, generate

system = System(out="my_polymer")
sequence = ["CC[*]"] + ["[*]CC[*]"] * 48 + ["[*]CC"]  # DOP = 50
poly = Polymer(chain_num=4, sequence=sequence)
generate(system, "pe", [poly], force_field="oplsaa")
```

For multi-force-field work, build the geometry once and type it per force field:

```python
from AutoPoly import GeometryBuilder, UnitTyper, BoxPacker

GeometryBuilder(system, "pe").build([poly])  # writes <out>/pe/geometry/
for ff in ("oplsaa", "gaff", "gaff2"):
    units = UnitTyper("<out>/pe/geometry", force_field=ff).type()
    BoxPacker(system, "pe").pack(units)
```

See the [quickstart](docs/getting-started/quickstart.md) and
[workflow guide](docs/guides/workflow.md) for full examples.

## [1.0.0]

Initial stable release: `Polymerization` workflow, OPLS-AA/GAFF/GAFF2/l-OPLS
typing, MC chain growth and placement, bead-spring models, LangChain agent
and CLI.
