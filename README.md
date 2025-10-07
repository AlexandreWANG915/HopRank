# HopRank: Self-Supervised LLM Preference-Tuning on Graphs for Few-Shot Node Classification

## Abstract

Large language models (LLMs) show great promise for text-attributed graphs (TAGs), yet current methods require abundant labeled data while underexploring the structural information in graph topology. We address this by leveraging the homophily principle to design a self-supervised approach. Our key insight is that training LLMs to predict connections implicitly teaches them class structure, since edges predominantly connect similar nodes. Based on this insight, we present HopRank, a framework that trains LLMs on graphs through self-supervised preference learning. We construct preference data via hierarchical hop-based sampling, then train LLMs with adaptive preference weighting that prioritizes informative training signals without requiring any class labels. During inference, we classify nodes by predicting which class's labeled anchors they would most likely connect to. Extensive experiments show HopRank matches GNN performance and substantially outperforms existing graph LLM methods without any labeled training data.


## Quick Start

### 1. Generate Preference Data

```bash
python data_generation/generator.py \
    --dataset cora \
    --num-choices 3 \
    --train-ratio 0.8 \
    --val-ratio 0.1
```

### 2. Train Model

```bash
python training/train.py \
    --datasets cora \
    --use-difficulty-weight true \
    --use-position-weight true
```

Generated YAML configs will be in `examples/train_lora/hoprank_batch/`

### 3. Run Training

```bash
llamafactory-cli train examples/train_lora/hoprank_batch/llama3_lora_hoprank_cora_*.yaml
```


## Project Structure

```
hoprank/
├── config/hoprank.yaml       # Training configuration
├── core/trainer.py           # HopRankTrainer implementation
├── data_generation/
│   └── generator.py          # Hop-stratified data generation
└── training/train.py         # Dataset registration & training
```
