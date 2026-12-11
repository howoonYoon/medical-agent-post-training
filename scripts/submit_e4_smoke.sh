#!/bin/bash
#$ -S /bin/bash
#$ -N sft-smoke-e4
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l gpu_type=a40
#$ -l tmem=16G
#$ -l h_rt=01:45:00

exec bash scripts/submit_sft.sh --beaker-smoke e4
