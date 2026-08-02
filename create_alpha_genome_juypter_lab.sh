#!/bin/bash
#SBATCH -J JUPYTERLAB_SLURM
#SBATCH --time=168:00:00
#SBATCH --mem=128G
#SBATCH --gres=localtmp:10G
#SBATCH --export=ALL
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/slurm_output_%j.txt
#SBATCH --error=logs/slurm_error_%j.txt

# export JUPYTER_PATH : override the default search path so only the shared env's kernel dir is scanned.
export JUPYTER_PATH=/fast/AG_Bunina/software_2/conda_envs/alpha_genome_v2_GROUP/share/jupyter

# export JUPYTER_DATA_DIR : isolate workspace state per job, in a job-scoped scratch location — not inside the shared env.
export JUPYTER_DATA_DIR=/tmp/jupyter_data_${SLURM_JOB_ID}
mkdir -p "${JUPYTER_DATA_DIR}"

# export JUPYTER_CONFIG_DIR : isolate user-level config (jupyter_lab_config.py, possibly last-workspace pointers) to a job-scoped dir.
export JUPYTER_CONFIG_DIR=/tmp/jupyter_config_${SLURM_JOB_ID}
# export JUPYTER_DATA_DIR : isolate workspace/session state, as before.
export JUPYTER_DATA_DIR=/tmp/jupyter_data_${SLURM_JOB_ID}
# export JUPYTER_RUNTIME_DIR : isolate runtime files (connection files, running-server lockfiles) — prevents a new job from detecting/reusing a running server's kernel connections.
export JUPYTER_RUNTIME_DIR=/tmp/jupyter_runtime_${SLURM_JOB_ID}
# export JUPYTER_PATH : as before, restrict kernel/extension search to the shared env only.
export JUPYTER_PATH=/fast/AG_Bunina/software_2/conda_envs/alpha_genome_v2_GROUP/share/jupyter

# mkdir -p : create all three job-scoped dirs before jupyter starts.
mkdir -p "${JUPYTER_CONFIG_DIR}" "${JUPYTER_DATA_DIR}" "${JUPYTER_RUNTIME_DIR}"

mkdir -p logs

# Source slurm environment
source /etc/profile.d/slurm.sh

# jupyter lab : launch the server from the shared group env.
# --ip / --port / --no-browser : standard remote-access flags.
# --ServerApp.root_dir : browsable filesystem root.
# --KernelSpecManager.allowed_kernelspecs : restrict visible kernels to only this one, bypassing directory-scan leakage.
# Important NOTE: Jupyter always lowercases kernel names internally on registration —
# --KernelSpecManager.allowed_kernelspecs must match the lowercased name exactly,
# or ALL kernels (including this one) silently disappear. You can verify with:
# jupyter kernelspec list.
# For that reason, instead of "alpha_genome_v2_GROUP", we supplied "alpha_genome_v2_group"
# to the KernelSpecManager.allowed_kernelspecs as the argument.

/fast/AG_Bunina/software_2/conda_envs/alpha_genome_v2_GROUP/bin/jupyter lab \
    --ip=${HOSTNAME} \
    --port=${SLURM_INTERACT_PORT} \
    --no-browser \
    --ServerApp.root_dir="/" \
    --KernelSpecManager.allowed_kernelspecs="alpha_genome_v2_group" |& \
  tee /dev/stderr | {
    grep -qP '\s{2}http://max' && \
      echo "Your jupyter server is running at: $(grep -P '\s{2}http://max' \
      logs/slurm_error_${SLURM_JOB_ID}.txt | awk '{print $1}')" | \
      mail -s "Jupyter started for job ${SLURM_JOB_ID} (${SLURM_JOB_NAME})" \
      ${SLURM_JOB_USER}
    cat >/dev/null
  }
