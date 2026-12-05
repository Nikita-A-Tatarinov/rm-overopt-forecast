# Sourced by every job. Cluster-specific settings live in environment variables, not here:
#   export SBATCH_ACCOUNT=<your account>     # read by sbatch itself
#   export SBATCH_QOS=<your QOS>             # optional, read by sbatch itself
#   export SBATCH_PARTITION=<gpu partition>  # optional, e.g. gpu-h200 or "gpu-h200,gpu-h100"
#   export HF_HOME=<big disk>/hf_cache       # where models are downloaded (~20 GB)
export PATH=$HOME/.local/bin:$PATH          # so batch jobs find uv
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
cd "$SLURM_SUBMIT_DIR"
