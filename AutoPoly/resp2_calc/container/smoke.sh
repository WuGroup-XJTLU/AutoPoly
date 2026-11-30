#!/bin/bash
set -e
cd /work
export PSI_SCRATCH=/work/scr
mkdir -p $PSI_SCRATCH
echo '== versions =='
psi4 --version
python -c 'import psiresp, rdkit, pyddx, qcengine; print("psiresp", psiresp.__version__); print("rdkit", rdkit.__version__); print("pyddx", pyddx.__version__)' 2>/dev/null
echo '== water ddX =='
psi4 -n 4 water_ddx.in water_ddx.out > /dev/null 2>&1
grep 'Total Energy =' water_ddx.out
echo '== monomer m06-2x =='
psi4 -n 4 monomer_m062x.in monomer_m062x.out > /dev/null 2>&1
grep 'Total Energy =' monomer_m062x.out
echo '== psiresp smoke (hf/sto-3g full RESP2 pipeline) =='
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -rf psiresp_working_directory
for i in 1 2 3 4; do
  python run_tier1.py --fchk SP_gas.fchk --smoke --out smoke_charges.json --ncores 4 --mem 8 > smoke_$i.log 2>&1 && break
  (cd psiresp_working_directory/single_point && bash run_single_point.sh) >> smoke_$i.log 2>&1
done
python -c 'import json; d=json.load(open("smoke_charges.json")); print("atoms:", len(d["q_resp2"]), "sum:", sum(d["q_resp2"]))'
echo SMOKE_ALLDONE
