#!/bin/bash

echo "==============================================="
echo "            TESTING ALL MODELS"
echo "==============================================="

MODELS=("Caputo_FractionalRNN" "FX1" "FX2" "StandardRNN" "LSTM" "GRU" "Transformer" "TransformerXL" "Informer")

for m in "${MODELS[@]}"
do
    echo "----------------------------------------------"
    echo "Testing Model: $m"
    echo "----------------------------------------------"

    python3 test.py \
        --model_choice "$m" \
        --save_name results_WTH_192 \
        --data_name WTH \
        --in_len 192 \
        --out_len 0 \
        --in_dim 11 \
        --out_dim 1
done

echo "==============================================="
echo "     All MODELS TESTED successfully!"
echo "==============================================="
