#!/bin/bash

echo "==============================================="
echo "     Starting training for multiple models..."
echo "==============================================="

MODELS=("Caputo_FractionalRNN" "FX1" "FX2" "StandardRNN" "LSTM" "GRU" "Transformer" "TransformerXL" "Informer")

for m in "${MODELS[@]}"
do
    echo
    echo "----------------------------------------------"
    echo "   Training Model: $m"
    echo "----------------------------------------------"

    python3 train.py \
        --model_choice "$m" \
        --save_name results_WTH_192 \
        --data_name WTH \
        --in_len 192 \
        --out_len 0 \
        --in_dim 11 \
        --out_dim 1
done

echo
echo "==============================================="
echo "      All models have been successfully trained!"
echo "==============================================="
