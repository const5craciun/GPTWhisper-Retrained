#!/bin/bash

#SBATCH --job-name=SV    # Job name
#SBATCH --output=job.%j.out                # Name of output file (%j expands to jobId)
#SBATCH --cpus-per-task=2                  # Schedule 2 cores
#SBATCH --time=24:00:00                    # Run time (hh:mm:ss) - run for one hour max
#SBATCH --gres=gpu:1                       # Request 1 GPU
#SBATCH --partition=scavenge              # Specify the partition
#SBATCH --nodelist=desktop1               # Specify the node
#SBATCH --mail-type=BEGIN,END,FAIL      #Send me a motherfucking email


echo "Running on $(hostname):"

# Load Conda module
module load Anaconda3

# Initialize Conda
eval "$(conda shell.bash hook)"

# Activate Conda environment
conda activate pytorchenv

# Install required packages
pip install transformers evaluate

# Verify Python and GPU setup
which python            # This should point to the Conda environment's Python
python -V               # Check Python version
python -c "import torch; print(torch.cuda.get_device_name(0))"

# Run your Python script
python swedish_evaluation.py

