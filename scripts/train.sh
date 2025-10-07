#!/bin/bash
# Train HopRank models

# Configuration
DATASETS=("cora" "citeseer" "pubmed")
USE_DIFFICULTY_WEIGHT="true"
USE_POSITION_WEIGHT="true"
PREF_BETA=0.1
PREF_FTX=0.5
LEARNING_RATE=5e-5
NUM_EPOCHS=3.0

echo "========================================"
echo "HopRank Training"
echo "========================================"
echo "Datasets: ${DATASETS[@]}"
echo "Difficulty weight: $USE_DIFFICULTY_WEIGHT"
echo "Position weight: $USE_POSITION_WEIGHT"
echo "Beta: $PREF_BETA"
echo "FTX: $PREF_FTX"
echo "Learning rate: $LEARNING_RATE"
echo "Epochs: $NUM_EPOCHS"
echo "========================================"

# Generate training configs
python training/train.py \
    --datasets "${DATASETS[@]}" \
    --use-difficulty-weight "$USE_DIFFICULTY_WEIGHT" \
    --use-position-weight "$USE_POSITION_WEIGHT" \
    --pref-beta $PREF_BETA \
    --pref-ftx $PREF_FTX \
    --learning-rate $LEARNING_RATE \
    --num-epochs $NUM_EPOCHS

if [ $? -ne 0 ]; then
    echo "Failed to generate training configs"
    exit 1
fi

echo ""
echo "Training configs generated successfully!"
echo "To start training, run:"
echo "  llamafactory-cli train examples/train_lora/hoprank_batch/llama3_lora_hoprank_*.yaml"
