#!/usr/bin/env python3
"""
Simple data loader for Cora, Citeseer, and Pubmed datasets
"""

import torch
import numpy as np
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T


class DatasetLoader:
    """Load supported academic citation datasets"""
    
    SUPPORTED_DATASETS = ['cora', 'citeseer', 'pubmed']
    
    def __init__(self, dataset_name, root='./dataset/', seed=42):
        """
        Args:
            dataset_name: Name of the dataset (cora, citeseer, or pubmed)
            root: Root directory for datasets
            seed: Random seed for reproducibility
        """
        if dataset_name.lower() not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset: {dataset_name}. "
                f"Supported datasets: {self.SUPPORTED_DATASETS}"
            )
        
        self.dataset_name = dataset_name.lower()
        self.root = root
        self.seed = seed
        
        # Set random seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    def load(self):
        """Load dataset using PyTorch Geometric"""
        dataset = Planetoid(
            self.root, 
            self.dataset_name,
            transform=T.NormalizeFeatures()
        )
        data = dataset[0]
        
        return data
    
    def get_class_names(self):
        """Get class names for the dataset"""
        class_names = {
            'cora': [
                'Case_Based',
                'Genetic_Algorithms',
                'Neural_Networks',
                'Probabilistic_Methods',
                'Reinforcement_Learning',
                'Rule_Learning',
                'Theory'
            ],
            'citeseer': [
                'Agents',
                'AI',
                'DB',
                'IR',
                'ML',
                'HCI'
            ],
            'pubmed': [
                'Diabetes_Mellitus_Experimental',
                'Diabetes_Mellitus_Type_1',
                'Diabetes_Mellitus_Type_2'
            ]
        }
        
        return class_names[self.dataset_name]


if __name__ == '__main__':
    # Test the loader
    for dataset in DatasetLoader.SUPPORTED_DATASETS:
        print(f"\nTesting {dataset}...")
        loader = DatasetLoader(dataset)
        data = loader.load()
        classes = loader.get_class_names()
        
        print(f"  Nodes: {data.num_nodes}")
        print(f"  Edges: {data.edge_index.shape[1]}")
        print(f"  Features: {data.x.shape[1]}")
        print(f"  Classes: {len(classes)}")
        print(f"  Class names: {classes}")
