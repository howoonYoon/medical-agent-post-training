#!/bin/bash
#$ -S /bin/bash
#$ -N sft-smoke-e3-a100
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l gpu_type=a100_80
#$ -l tmem=16G
#$ -l h_rt=01:45:00

exec bash scripts/submit_sft.sh --beaker-smoke e3 a100_80
