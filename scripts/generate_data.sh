#!/bin/bash
# Generate HopRank preference data for supported datasets

# Configuration
DATASETS=("cora" "citeseer" "pubmed")
DATA_ROOT="./dataset/"
SAVE_DIR="./data/link_prediction"
NUM_CHOICES=4
TRAIN_RATIO=0.8
VAL_RATIO=0.1
SEED=42

# Hop probability settings (for 4-choice)
HOP2_PROB=0.5
HOP3_PROB=0.3
HOP4_PROB=0.2

# Number of processes for parallel generation
NUM_PROCESSES=4

echo "========================================"
echo "HopRank Data Generation"
echo "========================================"
echo "Datasets: ${DATASETS[@]}"
echo "Number of choices: $NUM_CHOICES"
echo "Train/Val ratio: $TRAIN_RATIO / $VAL_RATIO"
echo "Hop probabilities: 2-hop=$HOP2_PROB, 3-hop=$HOP3_PROB, 4-hop=$HOP4_PROB"
echo "========================================"

# Generate data for each dataset
for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Generating data for $dataset..."
    
    python data_generation/generator.py \
        --dataset "$dataset" \
        --data-root "$DATA_ROOT" \
        --save-dir "$SAVE_DIR" \
        --seed $SEED \
        --train-ratio $TRAIN_RATIO \
        --val-ratio $VAL_RATIO \
        --hop2-rejected-prob $HOP2_PROB \
        --hop3-rejected-prob $HOP3_PROB \
        --hop4-rejected-prob $HOP4_PROB \
        --prompt-style multiple_choice \
        --num-choices $NUM_CHOICES \
        --response-format title \
        --choice-format ABCD \
        --num-processes $NUM_PROCESSES
    
    if [ $? -eq 0 ]; then
        echo "✓ Successfully generated data for $dataset"
    else
        echo "✗ Failed to generate data for $dataset"
        exit 1
    fi
done

echo ""
echo "========================================"
echo "Data generation completed!"
echo "========================================"
