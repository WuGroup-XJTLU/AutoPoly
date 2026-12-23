"""
Same rng_seed -> byte-identical geometry.json and system.data across
separate Python processes (regression).

generate() used to pass rng_seed only to the stage-3 packer: MC chain
growth drew from the unseeded global NumPy stream, and atactic tacticity
from the unseeded global ``random`` module, so two runs with the same seed
built different chains.  Each run here is a fresh interpreter with a
different PYTHONHASHSEED, so hash-order dependence would show up too.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

SCRIPT = r"""
import logging, sys
logging.disable(logging.WARNING)
from AutoPoly import System, Polymer, Molecule, generate
from AutoPoly.pipeline.geometry import GeometryConfig
out = sys.argv[1]
ps = (["CC(c1ccccc1)[*]"] + ["[*]CC([*])c1ccccc1"] * 4
      + ["[*]CC(c1ccccc1)"])
generate(System(out=out), "run",
         [Polymer(chain_num=2, sequence=ps, tacticity="atactic"),
          Molecule(Count=3, Smiles="CCO", Name="eth")],
         force_field="oplsaa",
         geometry_config=GeometryConfig(use_mc_chain_growth=True),
         rng_seed=7, box_size=70.0)
"""


def _run(tmp_path, label, hash_seed):
    out = tmp_path / label
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT)] + [p for p in [env.get("PYTHONPATH")] if p])
    subprocess.run([sys.executable, "-c", SCRIPT, str(out)], check=True,
                   cwd=str(tmp_path), env=env, capture_output=True)
    project = out / "run"
    return {
        rel: hashlib.sha256((project / rel).read_bytes()).hexdigest()
        for rel in ("geometry/geometry.json", "system.data")
    }


@pytest.mark.integration
@pytest.mark.slow
def test_same_seed_reproduces_outputs_across_processes(tmp_path):
    first = _run(tmp_path, "a", 1)
    second = _run(tmp_path, "b", 2)
    assert first == second
