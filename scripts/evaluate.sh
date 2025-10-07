#!/bin/bash
# Evaluate HopRank trained models

# Configuration
MODEL_PATH="output/llama3-8b/lora/cora_hoprank_4choice_base_wHP_b0.1_f0.5_lr5e5_e3"
DATASET="cora"
DEVICE=0
NUM_SAMPLES=1000
SEED=42

# Evaluation settings
KHOP=2
TOP_K=5
NUM_TRAIN_EXAMPLES=3
TRAIN_RATIO=1.0

echo "========================================"
echo "HopRank Model Evaluation"
echo "========================================"
echo "Model: $MODEL_PATH"
echo "Dataset: $DATASET"
echo "Device: cuda:$DEVICE"
echo "Samples: $NUM_SAMPLES"
echo "K-hop neighbors: $KHOP (top $TOP_K)"
echo "Train examples: $NUM_TRAIN_EXAMPLES"
echo "========================================"

python evaluation/evaluate.py \
    --model_path "$MODEL_PATH" \
    --device $DEVICE \
    --run $NUM_SAMPLES \
    --seed $SEED \
    --khop $KHOP \
    --top_k $TOP_K \
    --num_train_examples $NUM_TRAIN_EXAMPLES \
    --train_ratio $TRAIN_RATIO \
    --use_similarity

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Evaluation completed successfully!"
else
    echo ""
    echo "✗ Evaluation failed"
    exit 1
fi
