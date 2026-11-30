# AutoPoly agent guide

## Project overview

AutoPoly 2.0.0 is a Python library that builds atomistic and coarse-grained polymer systems and prepares LAMMPS data/input files. It supports explicit polymer sequences, small molecules, linear and ring chains, substrates, inorganic nanoparticles, reactive-MD templates, and graph-based bead-spring models. The normal user interface is Python (`System`, `Polymer`/`Molecule`, and `generate`); there is no console entry point in `pyproject.toml`.

Start with `README.md` for user-facing capabilities and `examples/README.md` for runnable workflows. Read the implementation and the nearest tests before changing a module. In particular:

- Pipeline changes: `AutoPoly/pipeline/`, `tests/integration/test_pipeline_stages.py`, and `tests/integration/test_contracts.py`.
- Polymer/SMILES changes: `AutoPoly/models/polymer.py`, `AutoPoly/monomers/`, and `docs/guides/complement-smiles.md`.
- Packing changes: `AutoPoly/packing/base.py`, `AutoPoly/packing/registry.py`, and the relevant strategy tests.
- Materials/nanocomposite changes: `AutoPoly/materials/qualification.py`, `docs/guides/nanocomposites.md`, and `tests/test_nanocomposite_lammps_smoke.py`.
- Documentation changes: `mkdocs.yml` and the page under `docs/`; examples are also embedded by tutorials.

Update the relevant guide, reference page, example, and this file when behavior or development workflows change. Treat code and tests as the authority when older documentation disagrees, then repair the stale documentation rather than propagating it.

### Technology and packaging

- `pyproject.toml` is the authoritative PEP 621 package configuration; `setup.py` is a setuptools compatibility shim that also supplies the Linux binary-wheel tag.
- Python `>=3.8` is declared. GitHub Actions tests Python 3.10, 3.11, and 3.12.
- Required Python runtime dependencies are NumPy and RDKit. OpenFF Toolkit and OpenFF NAGL are optional (`openff` extra); NAGL is excluded on Python 3.13 because of its DGL dependency. OpenFF imports must remain lazy.
- GAFF2 additionally uses a vendored AmberTools 26.0 runtime under `extern/ambertools/` (linux-x86_64 only), with pinned file hashes and an isolated temporary working directory. It needs no system `AMBERHOME`; missing or corrupted bundle files must fail rather than falling back to the old SMARTS typing. Preserve its GPL/cifparse notices and source-distribution restrictions.
- The top-level import deliberately retains `System` and bead-spring functionality when RDKit is unavailable, while setting RDKit-dependent exports to `None` and warning. Do not accidentally make RDKit-dependent imports unconditional.
- Moltemplate scripts, force-field `.lt` files, RDlt SMARTS/parameter data, and the GAFF2 AmberTools runtime are vendored under `AutoPoly/extern/`. Standard generation invokes the bundled `moltemplate.sh` through `bash`; a separate moltemplate installation is not required. LAMMPS is a separate executable used to run or smoke-test generated simulations, not to generate the files.
- `MANIFEST.in` and `[tool.setuptools.package-data]` ship the external runtime resources. Preserve those resources and their package-data rules when refactoring or building wheels. `setup.py` also marks the wheel as `py3-none-manylinux_2_17_x86_64`; do not revert it to a platform-independent wheel while ELF binaries are bundled.
- Documentation uses MkDocs Material, mkdocstrings, and Google-style Python docstrings.

### Runtime architecture

The one-shot `AutoPoly.pipeline.workflow.generate()` composes three independently usable stages:

1. **Geometry — `GeometryBuilder`** (`pipeline/geometry.py`): RDKit chain construction, conformers, chain placements, small molecules, and optional inorganic structures. It writes `<out>/<name>/geometry/geometry.json`, without force-field typing. Organic-only artifacts use format 1; artifacts with inorganic components use format 2. Readers accept both.
2. **Typing — `UnitTyper`** (`pipeline/typing.py`): joins whole-chain atom types/charges to geometry using atom-map numbers and writes reusable typed `.lt` files plus `<out>/<name>/build/<ff>/units.json`. The same geometry can be typed into separate force-field build directories.
3. **Packing — `BoxPacker`** (`pipeline/packer.py`): loads the `UnitLibrary`, selects a placement strategy, writes `system.lt`, runs bundled moltemplate by default, post-processes output, and writes LAMMPS files at the project root.

`pipeline/units.py` is the stage-2/stage-3 contract. Manifest format 2 separates `kind` (`polymer`, `molecule`, `inorganic`), `role` (`film`, `substrate`, `filler`, `graft`), and inorganic `geometry_type`; version-1 manifests are migrated in memory. Packing strategies consume the manifest and referenced files, not model objects or force-field-specific `.lt` parsing. Preserve backward readers and add migration/compatibility tests when changing either JSON contract.

Built-in placement strategies are `mc_random`, `grid`, `on_substrate`, and `nanocomposite_mc`, registered in `packing/registry.py`. `generate()` auto-selects substrate and nanoparticle strategies only when the strategy is left at its default; contradictory combinations must raise instead of being silently ignored. Custom strategies subclass `PlacementStrategy` and use `register_strategy()`.

The atomistic force-field registry in `core/conf.py` contains OPLS-AA, LOPLS, GAFF, GAFF2, DREIDING, and COMPASS. GAFF2 uses the vendored AmberTools backend and `gaff2.lt` (GAFF2 2.2.30); the other five use manually maintained SMARTS tables. GAFF and GAFF2 must retain separate parameter-source paths. OpenFF is a separate optional SMIRNOFF backend that generates a per-system `openff.lt`. Inorganic adapters and exact MD-qualified combinations are registered under `materials/`; do not infer MD readiness from the existence of geometry or parameters alone.

Coarse-grained bead-spring models are a parallel path in `models/bead_spring*.py` and `models/architectures.py`: explicit bead/bond graphs support linear, ring, star, comb, graft, tadpole, dendrimer, and custom architectures. They do not require RDKit. `generate()` uses the moltemplate backend by default, with `generate(backend="direct")` available for the direct writer.

### Source layout

| Path | Responsibility |
| --- | --- |
| `AutoPoly/core/` | Output paths, configuration and registries, validation, exceptions, logging, file operations, result models |
| `AutoPoly/models/` | `Polymer`, `Molecule`, coarse-grained architectures, bead-spring systems and writers |
| `AutoPoly/monomers/` | Complement-SMILES processing, chain assembly/splitting, conformers, monomer variants |
| `AutoPoly/pipeline/` | Geometry, typing, unit manifests, packing orchestration, inorganic typing, LAMMPS smoke checks |
| `AutoPoly/forcefields/` | Force-field management, GAFF analysis, optional OpenFF parameterization |
| `AutoPoly/mc/` | Monte Carlo chain growth, placement, and collision detection |
| `AutoPoly/packing/` | Packing contracts, strategy registry, grid/MC/substrate/nanocomposite placement, carve regions |
| `AutoPoly/materials/` | Inorganic structures, crystals, chemistry, force-field adapters, compatibility and qualification |
| `AutoPoly/nanoparticles/` | Nanoparticle public model, shapes, import/export, grafting, typing, coarse-grained fillers |
| `AutoPoly/surfaces/` | Built-in alpha-quartz and beta-cristobalite substrate builders and slab force-field tables |
| `AutoPoly/exporters/` | Shared moltemplate serialization for typed inorganic structures |
| `AutoPoly/reactor/` | Reaction detection/mapping and LAMMPS `fix bond/react` templates; includes AutoREACTER-derived MIT-licensed code |
| `AutoPoly/extern/` | Vendored moltemplate, RDlt code, SMARTS definitions, and force-field resources |
| `examples/` | Runnable end-to-end usage scripts; generated example directories are git-ignored |
| `tests/` | Unit, integration, materials/regression, and golden physical-equivalence tests |
| `docs/` | MkDocs guides, tutorials, and API reference |
| `tools/` | Development-only generators, including ASE-based crystal-table generation |

### Generated artifacts and side effects

A standard run writes below `<System out>/<name>/`:

- `geometry/geometry.json`: reusable force-field-independent geometry.
- `build/<ff>/`: typed reusable `.lt` files, coordinate/chain sidecars, and `units.json`.
- `moltemplate/`: regenerated working inputs and raw moltemplate output.
- `system.data`, `system.in.init`, `system.in.settings`, and usually `system.in.charges`: final LAMMPS input components.
- For applicable substrates/nanocomposites: `in.run`, `system.in.groups`, and `ff_compatibility.json`/`.md`.

`BoxPacker` deletes and recreates the project's `moltemplate/` directory on every pack. `System.cleanup_output_directory()` recursively deletes the entire configured output directory. Use temporary directories in tests and never point verification runs at a user's valuable output. Re-running an example creates ignored output under `examples/`; running the full pipeline can be computationally expensive even though it needs no LAMMPS executable.

## Planned work

No repository-wide pending tasks are recorded here. Known feature limitations are enforced in code—for example, nanoparticle fillers combined with a substrate are currently rejected—rather than tracked as an agent to-do list. Remove completed items immediately if a future task list is added.

## Rules for agents

### Setup, build, and documentation

Run commands from the repository root. Use a virtual environment appropriate to the host.

```bash
python -m pip install -e ".[dev]"
python -m build                 # wheel and sdist in dist/
```

For exact CI test parity, also install `pytest-randomly` and `hypothesis`; CI installs these in addition to the package and pytest plugins. To build or preview documentation:

```bash
python -m pip install -e ".[docs]"
mkdocs build --strict
mkdocs serve
```

There is no configured formatter, linter, type checker, or pre-commit runner. Do not claim such checks exist or introduce a new toolchain without being asked. There is also no automated package-release workflow in `.github/workflows/`; the documented deployment automation is for documentation only.

### Code conventions

- Write code and documentation in English, matching the existing project.
- Follow existing module idioms: four-space indentation, explicit relative imports inside the package, type annotations where practical, dataclasses for structured records/configuration, `pathlib.Path` for filesystem work, and Google-style docstrings for public APIs.
- Preserve public API compatibility. Naming is intentionally mixed: newer polymer APIs use `chain_num`, `sequence`, and derived `dop = len(sequence)`, while `Molecule` retains `Count`, `Smiles`, and `Name`. Do not rename these casually.
- Use project exceptions from `core/exceptions.py` and existing validation helpers. Preserve resource limits (`MAX_DOP` and `MAX_SEQUENCE_LENGTH` are 10000; `MAX_UNIQUE_MONOMERS` is 100) unless a reviewed requirement changes them.
- Extend the existing registries for force fields, materials, inorganic adapters, and packing strategies rather than adding parallel dispatch tables.
- Keep geometry independent of force fields. Preserve atom-map joins, periodic-boundary behavior, explicit random seeds, and reusable stage artifacts. Do not replace a failed placement with overlapping fallback coordinates.
- Keep optional dependencies optional. ASE is needed only by `tools/generate_crystal_tables.py`, not by AutoPoly itself.
- Preserve the AutoREACTER copyright/license notices in affected `reactor/` files and `AutoPoly/reactor/LICENSE` when modifying derived code.
- When changing public behavior, update docstrings, relevant pages under `docs/`, examples, `CHANGELOG.md`, and this guide as applicable. Some older docs describe pre-three-stage or direct-only bead-spring behavior; verify against current code before copying them.

### Testing and verification

`pytest.ini` enables verbose output, short tracebacks, and AutoPoly coverage reports (`htmlcov/` and terminal). Common commands are:

```bash
pytest                          # full suite, matching the project's standard test entry point
pytest tests/unit              # unit tests plus any integration-marked tests in that directory
pytest -m "not slow"           # exclude tests explicitly marked slow
pytest -m integration          # real pipeline/integration coverage; potentially expensive
pytest tests/test_nanocomposite_lammps_smoke.py
```

Add or update tests with the existing suite. Use `tmp_path`, `monkeypatch`, and `mocker` as appropriate; do not write generated systems into source directories. Unit tests should isolate algorithms and validation. Pipeline changes need real stage-level or end-to-end verification, not just imports: integration tests execute bundled moltemplate and inspect actual artifacts, topology, counts, determinism, and physical contracts.

- OpenFF tests skip when its optional toolkit is absent. Use `charge_method="gasteiger"` for lightweight OpenFF integration coverage when appropriate.
- Nanocomposite smoke tests always perform construction checks, but skip the dynamics portion if no `lmp`, `lmp_serial`, or `lmp_mpi` executable is on `PATH`. A skip is not evidence that LAMMPS dynamics passed.
- Some legacy reactor tests depend on a machine-local example and skip when it is absent; account for those skips when assessing reactor coverage.
- `tests/golden/` compares parsed physical content with numeric tolerance, not just bytes. Re-record with `python tests/golden/make_golden.py` (or `--slabs`) only for an intentional, documented output change; never regenerate goldens merely to make a failure disappear.
- CI runs the full pytest suite on Ubuntu/Python 3.10–3.12 and uploads Python 3.11 coverage to Codecov non-blockingly. Before completing a behavior change, run the nearest tests and the standard suite when feasible, and report any unrun external-tool coverage plainly.

### Safety and scientific correctness

- Treat SMILES, imported structure files, external `.lt` paths, and user-selected output paths as untrusted input. Reuse validation and avoid interpolating them into shell commands. New subprocess calls should use argument lists, explicit working directories, captured errors, and timeouts where appropriate.
- Do not disable collision checks, topology validation, charge checks, or qualification errors to obtain a seemingly successful build. Unqualified nanoparticle combinations remain geometry-only unless the caller explicitly supplies parameters and opts into `allow_unqualified=True`; adding an `md_ready` qualification requires corresponding test evidence, including LAMMPS smoke coverage.
- Generated files are starting points for molecular dynamics, not proof of scientific validity. Preserve warnings about Gasteiger charges, required equilibration, rigid/frozen inorganic components, and force-field compatibility. Do not adopt `parmchk2` or handwritten missing-parameter values as scientific defaults without user approval; inspect generated interaction counts because `improper_style none` or a successful `run 0` does not prove force-field completeness.
- Avoid unrequested network installs, external model downloads, long MD runs, or deletion of generated/reference data. Keep test and build artifacts out of commits unless they are intentional golden references.

### Continuous integration and deployment

`.github/workflows/test.yml` runs on pushes and pull requests to `main`, `v1.0`, and `v2.0`. `.github/workflows/docs.yml` builds with `mkdocs build --strict` on Python 3.12 and deploys `site/` to GitHub Pages after relevant changes on those branches; it also supports manual dispatch. Keep documentation links, snippets, and mkdocstrings references valid because strict mode is the merge gate.
