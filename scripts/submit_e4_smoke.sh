#!/bin/bash
#$ -S /bin/bash
#$ -N sft-smoke-e4
#$ -cwd
#$ -j y
#$ -l gpu=true
#$ -l tmem=16G
#$ -l h_rt=01:00:00

exec bash scripts/submit_sft.sh --beaker-smoke e4
