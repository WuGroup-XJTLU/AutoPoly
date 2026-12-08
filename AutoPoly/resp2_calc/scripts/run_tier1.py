#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tier 1: Psi4 + PsiRESP RESP2(0.5) on cis-PI trimer.

Vacuum + IEF-PCM(toluene) two-stage RESP fits, delta=0.5 average,
neutralisation identical to calc_RESP2.py (sum = 0 +/- 1e-4, residual
spread evenly). Usage:
    python run_tier1.py --fchk SP_gas.fchk --out charges_psiresp.json
    python run_tier1.py --fchk SP_gas.fchk --smoke     # HF/STO-3G pipeline check
"""
import argparse
import json
import re
import sys

import numpy as np


def parse_fchk(path):
    """Extract atomic symbols and current cartesian coordinates from fchk."""
    with open(path, "r", errors="replace") as f:
        text = f.read()

    def read_array(label, dtype, per_line):
        m = re.search(re.escape(label) + r"\s+\w+\s+N=\s*(\d+)\s*\n", text)
        if not m:
            raise ValueError("label not found: %s" % label)
        n = int(m.group(1))
        start = m.end()
        n_lines = (n + per_line - 1) // per_line
        block = text[start:].split("\n")[:n_lines]
        vals = " ".join(block).split()[:n]
        return np.array([dtype(v) for v in vals])

    znums = read_array("Atomic numbers", int, 6)
    coords = read_array("Current cartesian coordinates", float, 5)  # bohr
    period = [None, "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
              "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"]
    symbols = [period[z] for z in znums]
    return symbols, coords


COV_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
             "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20}
BOHR2ANG = 0.529177210903


def guess_connectivity(symbols, coords_bohr, tol=0.45):
    """Bond if distance < r1 + r2 + tol (angstrom). Returns [(i, j, 1.0)]."""
    xyz = np.asarray(coords_bohr).reshape(-1, 3) * BOHR2ANG
    conn = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            cut = COV_RADII[symbols[i]] + COV_RADII[symbols[j]] + tol
            if np.linalg.norm(xyz[i] - xyz[j]) < cut:
                conn.append((i, j, 1.0))
    return conn


def build_job(symbols, coords_bohr, method, basis, pcm_solvent=None):
    import qcelemental as qcel
    import psiresp
    from psiresp.qm import PCMOptions

    qcmol = qcel.models.Molecule(
        symbols=symbols,
        geometry=np.asarray(coords_bohr, dtype=float),  # bohr, qcschema native
        molecular_charge=0,
        molecular_multiplicity=1,
        connectivity=guess_connectivity(symbols, coords_bohr),
    )
    pm = psiresp.Molecule(
        qcmol=qcmol,
        optimize_geometry=False,          # use Gaussian-optimised geometry as-is
        keep_original_orientation=True,   # single orientation, matches Multiwfn
    )
    # psiresp 0.4.2 whitelists method/basis via pydantic Literal validators
    # (no def2-*, no b3lyp-d3bj) and validates on assignment too. Construct
    # with an allowed placeholder, then bypass pydantic attribute machinery.
    qm_opt = psiresp.QMEnergyOptions(method="b3lyp", basis="6-31g*")
    object.__setattr__(qm_opt, "method", method)
    object.__setattr__(qm_opt, "basis", basis)
    # MANDATORY for M06-2X on flexible chains: Psi4's default SCF thresholds
    # (e/d_convergence = 1e-6) can terminate at a *different* stationary
    # density than Gaussian's tight default (RMSDP 1e-8) -- observed 17 mEh /
    # 0.34 D divergence on this 41-atom trimer. With tight thresholds both
    # engines agree to ~2 mEh and <0.001 D (see attr/ experiments).
    qm_opt.keywords = {
        "e_convergence": 1e-10,
        "d_convergence": 1e-8,
    }
    if pcm_solvent:
        # PCMSolver's GePol cavity is numerically unstable for this flexible
        # trimer (S-matrix error for all parameter combos). Use Psi4's ddX
        # interface instead; model 'pcm' is the exact IEF-PCM equivalent,
        # matching the Gaussian scrf=IEFPCM reference. UFF radii match
        # Gaussian's default cavity.
        qm_opt.keywords.update({
            "ddx": True,
            "ddx_model": "pcm",
            "ddx_solvent": pcm_solvent,
            "ddx_radii_set": "uff",
        })
    job = psiresp.TwoStageRESP(molecules=[pm])
    job.n_processes = 1
    # psiresp default grid density (1.0/A^2) gives only ~1.5k fitting points
    # for this trimer vs Multiwfn's ~21k, leaving the fit under-determined.
    # 15.0/A^2 gives ~24k points, matching Multiwfn's MK grid density.
    job.grid_options = psiresp.GridOptions(vdw_point_density=15.0)
    job.qm_esp_options = qm_opt
    # standard two-stage RESP restraint heights (Amber convention, = Multiwfn)
    job.resp_options = psiresp.RespOptions(
        restraint_height_stage_1=0.0005,
        restraint_height_stage_2=0.001,
    )
    # Match Multiwfn's default equivalence policy exactly: equate H within
    # CH3/CH2 groups only; do NOT equate symmetric heavy atoms (Multiwfn
    # leaves them free).
    cc = psiresp.ChargeConstraintOptions()
    cc.symmetric_atoms_are_equivalent = False
    cc.symmetric_methyls = True
    cc.symmetric_methylenes = True
    job.charge_constraints = cc
    return job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fchk", required=True)
    ap.add_argument("--out", default="charges_psiresp.json")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--method", default=None, help="override QM method")
    ap.add_argument("--basis", default=None, help="override basis set")
    ap.add_argument("--ncores", type=int, default=16)
    ap.add_argument("--mem", type=int, default=64, help="GB")
    args = ap.parse_args()

    if args.smoke:
        method, basis = "hf", "sto-3g"
    else:
        method, basis = "b3lyp-d3bj", "def2-tzvp"  # psi4 requires hyphenated name
    if args.method:
        method = args.method
    if args.basis:
        basis = args.basis

    import qcengine
    _cfg = qcengine.config.get_config()
    _cfg.ncores = args.ncores
    _cfg.memory = args.mem

    symbols, coords = parse_fchk(args.fchk)
    print("parsed %d atoms from %s" % (len(symbols), args.fchk), flush=True)
    try:
        from loguru import logger
        logger.remove()
        logger.add(sys.stderr, level="DEBUG")
    except ImportError:
        pass

    results = {}
    for phase, solv in [("gas", None), ("solv", "toluene")]:
        print("=== phase: %s (%s/%s) ===" % (phase, method, basis), flush=True)
        job = build_job(symbols, coords, method, basis, pcm_solvent=solv)
        q = job.run()           # (n_mol, n_atoms) final stage-2 charges
        q = np.asarray(q).reshape(-1)
        results[phase] = q
        print("phase %s done, sum(q) = %.6f" % (phase, q.sum()), flush=True)

    # RESP2 delta = 0.5
    q2 = 0.5 * results["gas"] + 0.5 * results["solv"]
    resid = q2.sum()
    q2 = q2 - resid / len(q2)   # spread residual evenly, same as calc_RESP2.py
    print("RESP2 raw residual = %.6f e; after neutralisation sum = %.2e"
          % (resid, q2.sum()), flush=True)

    out = {
        "symbols": symbols,
        "method": method, "basis": basis,
        "delta": 0.5,
        "q_gas": results["gas"].tolist(),
        "q_solv": results["solv"].tolist(),
        "q_resp2": q2.tolist(),
        "residual_before_neutralisation": float(resid),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("written %s" % args.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
