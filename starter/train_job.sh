#!/bin/bash -l
# Example SCC batch job for the CS541 CPR challenge.
#
#   1. Copy it next to your code:  cp /projectnb/cs541/materials/cpr_challenge/starter/train_job.sh \
#                                     /projectnb/cs541/students/$USER/
#   2. Change the last command to run your own script (e.g. python train.py).
#   3. Submit from that folder:    cd /projectnb/cs541/students/$USER && qsub train_job.sh
#   4. Check on it:                qstat -u $USER        (qw = waiting, r = running)
#      Its output goes to cpr_train.o<job id> in the same folder. Cancel with: qdel <job id>
#
# The "#$" lines below are requests to the scheduler:
#$ -P cs541            # charge the course project
#$ -N cpr_train        # job name: shows in qstat and names the output file
#$ -l gpus=1           # one GPU
#$ -l gpu_c=7.5        # GPU compute capability 7.5 or newer: the course PyTorch can't use older GPUs
#$ -pe omp 4           # 4 CPU cores, e.g. for video decoding in your data loader
#$ -l h_rt=09:00:00    # time limit (hh:mm:ss); the job is stopped when it runs out. Max 48 h.
#$ -cwd                # run in the folder you submitted from
#$ -j y                # put errors in the same output file

# Keep track of information related to the current job
echo "=========================================================="
echo "Start date : $(date)"
echo "Job name   : $JOB_NAME"
echo "Job ID     : $JOB_ID"
echo "Node       : $(hostname)"
echo "=========================================================="

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt

# Keep downloaded models (Hugging Face, torchvision) out of your 10 GB home folder
export HF_HOME=/projectnb/cs541/students/$USER/.cache/huggingface
export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch

# The GPU this job got (nvidia-smi would list every GPU on the node, including other people's)
python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# Your work goes here. This example runs the starter and writes a valid (baseline) submission;
# replace it with your own script, e.g.:  python train.py
python /projectnb/cs541/students/laoba/cpr_project/train.py --out submission.csv

echo "End date   : $(date)"
