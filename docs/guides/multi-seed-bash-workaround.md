# Temporary multi-seed runs with a Bash wrapper

`generate()` writes to `<System out>/<name>/` and does not reject an existing
project. Reusing the same `System.out` and `name` therefore overwrites previous
outputs, and each packing run deletes and recreates that project's
`moltemplate/` directory.

Until run isolation is available in the Python API, an external Bash wrapper
can provide it. The wrapper runs one seed in a fresh staging directory, refuses
existing destinations, and renames the whole project only after generation
succeeds.

!!! warning "Scope of this workaround"
    This procedure protects results only when all generation goes through the
    wrapper. Direct calls to `generate()` still overwrite a project with the
    same output path and name. The wrapper is serial; do not run two wrappers
    against the same run root.

## Directory layout

Use a configuration identifier and a seed for every final destination. A short
hash of the input configuration distinguishes different systems that use the
same seed.

```text
seed_runs/
├── .staging/                       # New or failed runs only
└── <config-hash>/
    ├── seed_101/                   # One completed initial configuration
    │   ├── geometry/
    │   ├── build/
    │   ├── moltemplate/
    │   ├── system.data
    │   ├── system.in.init
    │   ├── system.in.settings
    │   ├── input.config            # Exact configuration passed to the generator
    │   └── run.json                # Version, seed, hashes, and status
    └── seed_102/
```

Keep staging and final destinations on the same filesystem so the final rename
does not copy the project between filesystems.

## Adapt the single-system Python script

Start with the existing script that generates one system. Keep its model
construction and `generate()` options, but read the output directory, seed, and
configuration path from these environment variables:

```python
import os
from pathlib import Path

from AutoPoly import System, generate

seed = int(os.environ["AUTOPOLY_SEED"])
out = os.environ["AUTOPOLY_OUT"]
config_path = Path(os.environ["AUTOPOLY_CONFIG"])

# Keep the existing model construction and generation options here.
# Read options from config_path if the script is configuration-driven.
system = System(out=out)
generate(
    system,
    "system",                 # Fixed temporary project name
    models,
    rng_seed=seed,
    **options,
)
```

Save this adapted entry point as `generate_one.py`. It must create exactly one
project named `system`, exit with status zero only after `generate()` succeeds,
and propagate exceptions instead of hiding them. Do not call
`System.cleanup_output_directory()`.

The configuration format is controlled by the user's script; AutoPoly does not
require a particular configuration-file schema for this workaround.

## Bash wrapper

The following Linux/Bash example provides the complete serial workflow. It
uses Python for JSON and SHA-256 handling, so it does not require `jq`.

```bash
#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
if (( $# < 2 )); then
    echo "Usage: $0 CONFIG SEED [SEED ...]" >&2
    exit 2
fi

CONFIG="$1"
shift
RUN_ROOT="${AUTOPOLY_RUN_ROOT:-$PWD/seed_runs}"
if [[ ! -f "$CONFIG" ]]; then
    echo "Configuration not found: $CONFIG" >&2
    exit 2
fi

CONFIG="$($PYTHON -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$CONFIG")"
CONFIG_ID="$($PYTHON -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()[:16])' "$CONFIG")"
mkdir -p "$RUN_ROOT/.staging"

record_run() {
    local status="$1"
    local seed="$2"
    local project="$3"
    local detail="$4"
    local stage="$5"

    "$PYTHON" - \
        "$stage/run.json" "$status" "$seed" "$CONFIG" "$CONFIG_ID" \
        "$project" "$detail" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

metadata_path = Path(sys.argv[1])
status = sys.argv[2]
seed = int(sys.argv[3])
config_path = Path(sys.argv[4])
config_id = sys.argv[5]
project = Path(sys.argv[6])
detail = sys.argv[7]
now = datetime.now(timezone.utc).isoformat()

try:
    autopoly_version = version("AutoPoly")
except PackageNotFoundError:
    autopoly_version = "unknown"

metadata = {}
if metadata_path.exists():
    metadata = json.loads(metadata_path.read_text())

metadata.update({
    "schema_version": 1,
    "run_id": f"{config_id}-seed-{seed}",
    "status": status,
    "seed": seed,
    "autopoly_version": autopoly_version,
    "config": {
        "source_path": str(config_path),
        "snapshot": "input.config",
        "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    },
})
metadata.setdefault("started_at", now)
metadata["finished_at"] = None if status == "running" else now
if detail != "-":
    metadata["detail"] = detail

outputs = []
if project.is_dir():
    for path in sorted(p for p in project.rglob("*") if p.is_file()):
        outputs.append({
            "path": str(path.relative_to(project)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
metadata["outputs"] = outputs
metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
PY
}

overall=0
for seed in "$@"; do
    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
        echo "Seed must be a non-negative integer: $seed" >&2
        exit 2
    fi

    final="$RUN_ROOT/$CONFIG_ID/seed_$seed"
    stage="$RUN_ROOT/.staging/${CONFIG_ID}_seed_${seed}"
    project="$stage/system"

    if [[ -e "$final" ]]; then
        echo "Refusing existing destination: $final" >&2
        overall=1
        continue
    fi
    if [[ -e "$stage" ]]; then
        echo "Refusing existing staging directory: $stage" >&2
        echo "Inspect or move it before retrying this seed." >&2
        overall=1
        continue
    fi

    mkdir -p "$stage"
    cp -- "$CONFIG" "$stage/input.config"
    record_run running "$seed" "$project" "-" "$stage"

    if AUTOPOLY_SEED="$seed" \
       AUTOPOLY_OUT="$stage" \
       AUTOPOLY_CONFIG="$stage/input.config" \
       "$PYTHON" generate_one.py; then
        if [[ -f "$project/system.data" && \
              -f "$project/system.in.init" && \
              -f "$project/system.in.settings" ]]; then
            record_run succeeded "$seed" "$project" "-" "$stage"
            mv -- "$stage/input.config" "$project/input.config"
            mv -- "$stage/run.json" "$project/run.json"
            mkdir -p "$(dirname "$final")"
            mv -T -- "$project" "$final"
            rmdir -- "$stage"
            echo "Completed seed $seed: $final"
        else
            record_run failed "$seed" "$project" \
                "missing required LAMMPS outputs" "$stage"
            echo "Seed $seed has incomplete outputs; kept $stage" >&2
            overall=1
        fi
    else
        rc=$?
        record_run failed "$seed" "$project" \
            "generator exit code $rc" "$stage"
        echo "Seed $seed failed; kept $stage" >&2
        overall=1
    fi
done

exit "$overall"
```

Save it as `run_seeds.sh` beside `generate_one.py`, then run:

```bash
chmod +x run_seeds.sh
AUTOPOLY_RUN_ROOT="$PWD/seed_runs" \
    ./run_seeds.sh path/to/config.json 101 102 103
```

The wrapper continues with later seeds after an individual failure, but exits
with a nonzero status if any seed failed or was skipped. A completely
successful batch exits with status zero.

## Result and failure handling

For a successful seed, `run.json` records:

- the master seed and short configuration-based run ID;
- the AutoPoly package version;
- the input configuration's full SHA-256 and its saved snapshot;
- SHA-256 values for all generated project files;
- `succeeded` status and UTC start/finish timestamps.

The output hashes are calculated before `run.json` and `input.config` are moved
into the project, so the run metadata does not recursively hash itself.

For a failed or incomplete seed, the wrapper leaves the staging directory in
place and records `failed`, partial output hashes, and the failure detail.
Inspect or move that directory before retrying the same configuration and seed.
The wrapper never reuses it automatically.

When retrying a completed seed, either choose a new run root or deliberately
move the existing final directory elsewhere. Do not delete a completed run to
make the wrapper accept it.

## Operational rules

- Move the **whole** `system/` project. Do not separate `system.data` from its
  `geometry/`, `build/`, `moltemplate/`, and `system.in.*` files.
- Do not rename internal subdirectories after generation. Current manifest and
  moltemplate references are relative to the project layout.
- If a custom generator writes absolute paths into its own files, account for
  those paths separately before moving its results.
- Do not share a staging directory between seeds or between wrapper processes.
- Do not call `System.cleanup_output_directory()` in the generator or wrapper.
- Keep this workflow serial. The existence checks are not a distributed lock.

## See also

- [MC Placement & Chain Growth](mc-placement.md) — master and stage-level seeds
- [Output Files](output-files.md) — generated project contents
- [The 3-Step Workflow](workflow.md) — geometry, typing, and packing artifacts
