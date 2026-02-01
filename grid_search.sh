#!/bin/bash

echo "==============================================="
echo "          GRID SEARCH STARTED"
echo "==============================================="

MODELS=("Caputo")

for m in "${MODELS[@]}"
do
    echo "----------------------------------------------"
    echo "Grid Searching Model: $m"
    echo "----------------------------------------------"

    python3 grid_search.py \
        --model_choice "$m" \
        --save_name results_WTH_192 \
        --data_name WTH \
        --in_len 192 \
        --out_len 0 \
        --in_dim 11 \
        --out_dim 1
done

echo "==============================================="
echo "         GRID SEARCH FINISHED!"
echo "==============================================="
