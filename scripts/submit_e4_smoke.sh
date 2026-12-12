#!/bin/bash
#$ -S /bin/bash
#$ -N sft-smoke-e4-rtx3090
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l gpu_type=rtx3090
#$ -l tmem=16G
#$ -l h_rt=01:00:00

exec bash scripts/submit_sft.sh --beaker-smoke e4
