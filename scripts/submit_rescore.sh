#!/usr/bin/env bash
# submit one slurm job that rescores the saved eval results with the current scorers
# (scripts/rescore_evals.py): no model is loaded and nothing is generated, but isambard has
# no cpu partition, so the job takes one gpu's share of a node for its cpus. a job that
# hits the time limit can be submitted again, and carries on with the files not yet done.
#
#   bash scripts/submit_rescore.sh
#   RESCORE_WORKERS=24 bash scripts/submit_rescore.sh

ACCOUNT="brics.u6yb"
PARTITION="workq"
TIME="12:00:00"
# files scored at the same time, each running its answers one by one in its own venv
WORKERS="${RESCORE_WORKERS:-16}"
# the main paper runs and baselines; the ablation folders (02, 03_*, 04_*) are rescored later
ROOTS="output/qwen3-8b output/olmo3-7b output/seed-coder-8b output/qwen3-14b output/baselines"

log_dir="logs/rescore-$(date +%y%m%dT%H%M%S)"
mkdir -p "$log_dir"

job_id=$(sbatch --parsable <<EOF
#!/bin/bash -l
#SBATCH --job-name=reuse-rescore
#SBATCH --output=${log_dir}/rescore-%j.out
#SBATCH --account=${ACCOUNT}
#SBATCH --partition=${PARTITION}
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=${TIME}

source ./scripts/setup_job.sh

python scripts/rescore_evals.py \
    --root ${ROOTS} \
    --workers ${WORKERS} \
    --summary ${log_dir}/rescore_summary.jsonl
EOF
)

echo "Submitted rescore job $job_id - follow it with:"
echo "  tail -f ${log_dir}/rescore-${job_id}.out"
