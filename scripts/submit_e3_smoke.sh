#!/bin/bash
#$ -S /bin/bash
#$ -N sft-smoke-e3
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l gpu_type=a40
#$ -l tmem=16G
#$ -l h_rt=02:00:00

exec bash scripts/submit_sft.sh --beaker-smoke e3
