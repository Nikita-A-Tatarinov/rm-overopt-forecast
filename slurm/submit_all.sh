#!/bin/bash
# Submit the full experiment as a SLURM dependency chain, from the repo root:
#   export SBATCH_ACCOUNT=<your account>   # plus SBATCH_QOS / SBATCH_PARTITION if your cluster needs them
#   bash slurm/submit_all.sh
# Each job starts when the jobs it needs have succeeded. If one fails, the jobs after it stay
# pending with reason DependencyNeverSatisfied: check logs/, cancel them, and resubmit from there.
set -euo pipefail
cd "$(dirname "$0")/.."
PREP=$(sbatch --parsable slurm/prepare_data.sbatch)
SAMPLE=$(sbatch --parsable --dependency=afterok:$PREP slurm/sample_bon.sbatch)
GOLD=$(sbatch --parsable --dependency=afterok:$SAMPLE slurm/score_gold_bon.sbatch)
RM=$(sbatch --parsable --dependency=afterok:$SAMPLE slurm/proxy_rms.sbatch)
PPO=$(sbatch --parsable --dependency=afterok:$RM slurm/ppo.sbatch)
ANA=$(sbatch --parsable --dependency=afterok:$GOLD:$RM:$PPO slurm/analyze.sbatch)
echo "prepare=$PREP sample=$SAMPLE gold=$GOLD proxy_rms=$RM ppo=$PPO analyze=$ANA"
