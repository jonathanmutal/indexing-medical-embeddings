#!/usr/bin/bash
data="${1}"
output_dir="${2}"

uv run ./scripts/python/data/split_canonicals.py \
    --input-file ${data} \
    --out-dir ${output_dir} \
    --train-ratio 0.9 \
    --dev-ratio 0.05 \
    --test-ratio 0.05

