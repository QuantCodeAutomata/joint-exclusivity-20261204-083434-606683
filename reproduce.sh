#!/usr/bin/env bash
set -e
pip install -r requirements.txt
python -m pytest -q
for n in $(seq 1 14); do python -m exp.exp_$n; done
