#!/bin/bash
#SBATCH --partition=cpuXeon6458
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=normal
#SBATCH --job-name=resp2_smoke
#SBATCH --output=smoke_slurm_%j.out

module load singularity/3.7.1
cd $HOME/tmp/resp2_container_test
echo "node: $(hostname), cpus: $SLURM_CPUS_PER_TASK"
if [ ! -f resp2.sif ]; then
  singularity build resp2.sif docker-archive://resp2_1.1.tar.gz
fi
singularity exec --bind $PWD/work:/work resp2.sif /work/smoke.sh
echo SLURM_JOB_DONE
