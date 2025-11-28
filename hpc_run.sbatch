#!/bin/bash
#SBATCH --job-name=apptainer_run
#SBATCH -p gpu
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%x.out
#SBATCH --error=%x.err

PROJECT_DIR="path/to/project/"

IMAGE_PATH="${PROJECT_DIR}env_image.sif"
apptainer exec \
    -B "${PROJECT_DIR}plm.py":/opt/code/plm.py \
    -B "${PROJECT_DIR}test.csv":/opt/code/test.csv \
    -B "${PROJECT_DIR}output_app":/opt/code/output_app \
    "${IMAGE_PATH}" \
    python3 /opt/code/plm.py --model esm2 --target PSR --regression --output_dir output_app