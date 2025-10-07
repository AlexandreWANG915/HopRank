import argparse
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple, Set
import os
import sys
import json
import random
import numpy as np
import networkx as nx
from tqdm import tqdm
import jsonlines
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize


from load_data.load import load_data
import multiprocessing as mp
from functools import partial


@dataclass
class LinkPredictionConfig:
    """Configuration parameters"""
    seed: int = 42
    dataset_name: str = 'cora'
    data_root: str = 'dataset/'
    save_dir: str = './data/link_prediction/'
    
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    num_samples: int = -1
    
    hop2_rejected_prob: float = 0.5       # 2-hoprejected（450%）
    hop3_rejected_prob: float = 0.3       # 3-hoprejected（430%）
    hop4_rejected_prob: float = 0.2       # 4-hoprejected（420%）
    
    use_llama_embeddings: bool = False
    embedding_dir: str = 'node_embeddings'
    
    include_neighborhood: bool = True
    neighborhood_hops: int = 2
    max_neighbors_per_hop: int = 5
    
    prompt_style: str = 'binary'          # 'binary', 'multiple_choice'
    num_choices: int = 4                  # （multiple_choice）
    response_format: str = 'letter'       # 'letter' (A/B/C/D), 'content' ()
    choice_format: str = 'ABCD'           # 'ABCD'  '1234'
    
    num_processes: int = 4
    
    negative_sampling_strategy: str = 'random'  # 'random', '2hop', 'mixed'
    num_negatives_per_positive: int = 1
    mixed_2hop_ratio: float = 0.5              # 2-hop
    
    def __post_init__(self):
        """Configuration parameters"""
        total_ratio = self.train_ratio + self.val_ratio
        if abs(total_ratio + (1 - total_ratio) - 1.0) > 1e-6:
            print(f"Warning: train_ratio({self.train_ratio}) + val_ratio({self.val_ratio}) = {total_ratio}, test_ratio{1-total_ratio:.2f}")
        self.test_ratio = 1.0 - total_ratio
        
        if self.num_choices == 3:
            self.hop2_rejected_prob = 0.7
            self.hop3_rejected_prob = 0.3
            self.hop4_rejected_prob = 0.0  # 0%（34-hop）
        
        format_suffix = f"{self.response_format}_{self.choice_format}" if self.response_format == 'letter' else self.response_format
        self.save_path = os.path.join(
            self.save_dir,
            self.dataset_name,
            f"mc{self.num_choices}_choices_{format_suffix}_hoprank"
        )
        
        os.makedirs(self.save_path, exist_ok=True)
        
        if self.num_processes == -1:
            self.num_processes = mp.cpu_count()
        elif self.num_processes <= 0:
            self.num_processes = 1
        
    @classmethod
    def from_args(cls, args: argparse.Namespace) -> 'LinkPredictionConfig':
        """Configuration parameters"""
        return cls(
            seed=args.seed,
            dataset_name=args.dataset,
            data_root=args.data_root,
            save_dir=args.save_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            num_samples=args.num_samples,
            hop2_rejected_prob=args.hop2_rejected_prob,
            hop3_rejected_prob=args.hop3_rejected_prob,
            hop4_rejected_prob=args.hop4_rejected_prob,
            use_llama_embeddings=args.use_llama_embeddings,
            embedding_dir=args.embedding_dir,
            include_neighborhood=args.include_neighborhood,
            neighborhood_hops=args.neighborhood_hops,
            max_neighbors_per_hop=args.max_neighbors_per_hop,
            prompt_style=args.prompt_style,
            num_choices=args.num_choices,
            num_processes=args.num_processes,
            response_format=args.response_format,
            choice_format=args.choice_format
        )


class UnifiedDataLoader:
    """Configuration parameters"""
    def __init__(self, dataset_name: str, root: str = 'dataset/', seed: int = 0):
        self.dataset_name = dataset_name.lower()
        self.root = root
        self.seed = seed
        
    def load_data(self):
        """Configuration parameters"""
        data, text, self.classes, self.class_descs = load_data(self.dataset_name, seed=self.seed)
        
        nodeid2paperid = {i: str(i) for i in range(data.num_nodes)}
        
        return data, nodeid2paperid
    
    def get_paper_info(self):
        """Configuration parameters"""
        data, text, _, _ = load_data(self.dataset_name, seed=self.seed)
        
        if not text or len(text) == 0:
            raise ValueError(f"Dataset '{self.dataset_name}' has no text information")
        
        _, nodeid2paperid = self.load_data()
        
        dataset_type = self._detect_dataset_type()
        
        paper_info = {}
        
        for i, t in enumerate(text):
            pid = nodeid2paperid[i]
            
            if dataset_type == 'academic':
                title, abstract = self._parse_academic_text(t)
                paper_info[pid] = {
                    "title": title,
                    "abstract": abstract
                }
            else:
                name, description = self._parse_general_text(t, dataset_type)
                paper_info[pid] = {
                    "title": name,
                    "abstract": description
                }
        
        return paper_info
    
    def _detect_dataset_type(self):
        academic_datasets = ['cora', 'citeseer', 'pubmed']
        
        if self.dataset_name in academic_datasets:
            return 'academic'
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}. Only 'cora', 'citeseer', and 'pubmed' are supported.")
    
    
    def _parse_academic_text(self, text):
        """Configuration parameters"""
        title = ""
        abstract = ""
        
        if "Title:" in text and "Abstract:" in text:
            parts = text.split("Abstract:")
            title = parts[0].replace("Title:", "").strip()
            if len(parts) > 1:
                abstract = parts[1].strip()
        elif "Title:" in text:
            title = text.replace("Title:", "").strip()
            abstract = ""
        else:
            text_clean = text.strip()
            if len(text_clean) > 50:
                first_part = text_clean[:100]
                split_pos = 50
                for punct in ['.', '?', '!']:
                    pos = first_part.find(punct)
                    if pos != -1 and pos > 20:
                        split_pos = pos + 1
                        break
                
                title = text_clean[:split_pos].strip()
                abstract = text_clean[split_pos:].strip()
            else:
                title = text_clean
                abstract = ""
        
        return title, abstract
    
    def _parse_general_text(self, text, dataset_type):
        """Configuration parameters"""
        text_clean = text.strip()
        
        # Only academic datasets supported
        return text.strip(), ''


def process_edge_worker(edge_data, generator_data):
    """
    
    
    Args:
        edge_data: (edge, split_type, graph_edges, target_idx)
        generator_data: 
    """
    edge, split_type, graph_edges, target_idx = edge_data
    source, target = edge
    
    config, nodeid2paperid, paper_info_dict, dataset_type, features, data_num_nodes = generator_data
    
    graph = nx.Graph()
    graph.add_nodes_from(range(data_num_nodes))
    graph.add_edges_from(graph_edges)
    
    class TempGenerator:
        def __init__(self):
            self.config = config
            self.nodeid2paperid = nodeid2paperid
            self.paper_info_dict = paper_info_dict
            self.dataset_type = dataset_type
            self.features = features
            self.data_num_nodes = data_num_nodes
        
        def create_link_prediction_prompt(self, source_node, target_node, link_exists, is_training=True):
            source_item = self.paper_info_dict[self.nodeid2paperid[source_node]]
            target_item = self.paper_info_dict[self.nodeid2paperid[target_node]]
            
            if self.config.prompt_style == 'binary':
                prompt = self._create_binary_prompt(source_item, target_item, self.dataset_type)
                response = "Yes" if link_exists else "No"
            return prompt, response
        
        def _create_binary_prompt(self, source_item, target_item, dataset_type):
            if dataset_type == 'academic':
                return f"""Given two academic papers, predict whether they have a citation relationship.

Paper A: '{source_item['title']}'
Abstract: {source_item['abstract']}

Paper B: '{target_item['title']}'
Abstract: {target_item['abstract']}

Do these papers have a citation relationship? Answer 'Yes' or 'No'."""

            else:
                return f"""Given two items from a network, predict whether they are connected or related.

Item A: '{source_item['title']}'
Description: {source_item['abstract']}

Item B: '{target_item['title']}'
Description: {target_item['abstract']}

Are these items connected or related? Answer 'Yes' or 'No'."""
        
        def sample_negative_edges(self, node, num_negatives, graph):
            negatives = []
            all_nodes = set(range(self.data_num_nodes))
            existing_neighbors = set(graph.neighbors(node))
            existing_neighbors.add(node)
            
            if self.config.negative_sampling_strategy == 'random':
                candidates = list(all_nodes - existing_neighbors)
                if len(candidates) >= num_negatives:
                    negatives = random.sample(candidates, num_negatives)
                    
            elif self.config.negative_sampling_strategy == '2hop':
                two_hop_neighbors = set()
                for neighbor in graph.neighbors(node):
                    two_hop_neighbors.update(graph.neighbors(neighbor))
                two_hop_neighbors -= existing_neighbors
                two_hop_neighbors.discard(node)
                
                candidates = list(two_hop_neighbors)
                if len(candidates) >= num_negatives:
                    negatives = random.sample(candidates, num_negatives)
                else:
                    negatives = candidates
                    remaining = num_negatives - len(negatives)
                    other_candidates = list(all_nodes - existing_neighbors - two_hop_neighbors)
                    if other_candidates and remaining > 0:
                        negatives.extend(random.sample(other_candidates, min(remaining, len(other_candidates))))
                        
            elif self.config.negative_sampling_strategy == 'mixed':
                num_2hop = int(num_negatives * self.config.mixed_2hop_ratio)
                num_random = num_negatives - num_2hop
                
                two_hop_neighbors = set()
                for neighbor in graph.neighbors(node):
                    two_hop_neighbors.update(graph.neighbors(neighbor))
                two_hop_neighbors -= existing_neighbors
                two_hop_neighbors.discard(node)
                
                candidates_2hop = list(two_hop_neighbors)
                if candidates_2hop:
                    negatives_2hop = random.sample(candidates_2hop, min(num_2hop, len(candidates_2hop)))
                    negatives.extend(negatives_2hop)
                
                remaining = num_negatives - len(negatives)
                if remaining > 0:
                    candidates_random = list(all_nodes - existing_neighbors - set(negatives))
                    if candidates_random:
                        negatives_random = random.sample(candidates_random, min(remaining, len(candidates_random)))
                        negatives.extend(negatives_random)
                        
            return negatives
    
    temp_gen = TempGenerator()
    samples = []
    
    random.seed(config.seed + target_idx)
    np.random.seed(config.seed + target_idx)
    
    prompt, response = temp_gen.create_link_prediction_prompt(source, target, True, split_type != "test")
    positive_sample = {
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": response}
        ],
        "source_node": int(source),
        "target_node": int(target),
        "link_exists": True,
        "source_paper_id": nodeid2paperid[source],
        "target_paper_id": nodeid2paperid[target],
        "split": split_type
    }
    samples.append(positive_sample)
    
    negative_targets = temp_gen.sample_negative_edges(
        source, 
        config.num_negatives_per_positive,
        graph
    )
    
    for neg_target in negative_targets:
        prompt, response = temp_gen.create_link_prediction_prompt(source, neg_target, False, split_type != "test")
        negative_sample = {
            "conversations": [
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": response}
            ],
            "source_node": int(source),
            "target_node": int(neg_target),
            "link_exists": False,
            "source_paper_id": nodeid2paperid[source],
            "target_paper_id": nodeid2paperid[neg_target],
            "split": split_type
        }
        samples.append(negative_sample)
    
    return samples


class LinkPredictionGenerator:
    def __init__(self, config: LinkPredictionConfig):
        self.config = config
        
        random.seed(config.seed)
        np.random.seed(config.seed)
        
        self.loader = UnifiedDataLoader(config.dataset_name, config.data_root, config.seed)
        self.data, self.nodeid2paperid = self.loader.load_data()
        
        edges = self.data.edge_index.numpy().T
        self.G = nx.Graph()
        self.G.add_nodes_from(range(self.data.num_nodes))
        self.G.add_edges_from(edges)
        
        self.paper_info_dict = self.loader.get_paper_info()
        
        self.dataset_type = self.loader._detect_dataset_type()
        
        if config.use_llama_embeddings:
            self._load_llama_embeddings()
        else:
            self.features = self.data.x.numpy()
            self.features = normalize(self.features, axis=1, norm='l2')
            
        self.similarity_cache = {}
        
        print(f" {config.dataset_name}")
        print(f" {self.data.num_nodes}")
        print(f" {len(self.G.edges())}")
        print(f" {self.features.shape[1]}")
        print(f"Prompt style: {config.prompt_style}")
        print("HopRank format:")
        print("  - 2D weighting: difficulty + position")
        print("  - Hop-stratified sampling (2-hop, 3-hop, 4-hop)")
        print("  - Listwise: 1 chosen + N rejected")
        print(f"  - Response format: {config.response_format}")
        print(f"  - Number of choices: {config.num_choices}")
        print("HopRank format:")
        print(f"  - 2-hop: {config.hop2_rejected_prob}")
        print(f"  - 3-hop: {config.hop3_rejected_prob}")
        print(f"  - 4-hop: {config.hop4_rejected_prob}")

    def _load_llama_embeddings(self):
        """Configuration parameters"""
        embedding_path = os.path.join(
            self.config.embedding_dir, 
            f"{self.config.dataset_name}_node_embeddings.npy"
        )
        
        if not os.path.exists(embedding_path):
            raise FileNotFoundError(f"Embedding file not found: {embedding_path}")
        
        print(f"Loading LLaMA embeddings: {embedding_path}")
        self.features = np.load(embedding_path)
        
        if len(self.features) != self.data.num_nodes:
            raise ValueError(f" ({len(self.features)})  ({self.data.num_nodes}) ")
        
        self.features = normalize(self.features, axis=1, norm='l2')
        print(f"Embeddings shape: {self.features.shape}")

    def get_node_similarity(self, node1, node2):
        """Configuration parameters"""
        node_pair = (min(node1, node2), max(node1, node2))
        
        if node_pair in self.similarity_cache:
            return self.similarity_cache[node_pair]
        
        feat1 = self.features[node1]
        feat2 = self.features[node2]
        similarity = np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2))
        
        self.similarity_cache[node_pair] = similarity
        
        return similarity

    def get_nodes_by_hop_distance(self, source_node, target_hop, graph=None):
        """Configuration parameters"""
        if graph is None:
            graph = self.train_G
            
        nodes_at_hop = []
        
        try:
            path_lengths = nx.single_source_shortest_path_length(graph, source_node)
            
            for node, distance in path_lengths.items():
                if distance == target_hop:
                    nodes_at_hop.append(node)
                    
        except Exception as e:
            print(f" {e}")
            
        return nodes_at_hop

    def sample_hop_based_negatives(self, source_node, num_negatives, graph):
        """Configuration parameters"""
        negatives = []
        
        hop2_nodes = self.get_nodes_by_hop_distance(source_node, 2, graph)
        hop3_nodes = self.get_nodes_by_hop_distance(source_node, 3, graph)
        hop4_nodes = self.get_nodes_by_hop_distance(source_node, 4, graph)
        hop5_nodes = self.get_nodes_by_hop_distance(source_node, 5, graph)
        
        hop_sequence = [2, 3, 4, 5, 6]
        
        for hop_dist in hop_sequence:
            if len(negatives) >= num_negatives:
                break
                
            if hop_dist == 2:
                candidates = hop2_nodes
            elif hop_dist == 3:
                candidates = hop3_nodes
            elif hop_dist == 4:
                candidates = hop4_nodes
            elif hop_dist == 5:
                candidates = hop5_nodes
            else:
                candidates = self.get_nodes_by_hop_distance(source_node, hop_dist, graph)
            
            if candidates:
                sampled_node = random.choice(candidates)
                negatives.append((sampled_node, hop_dist))
        
        if len(negatives) < num_negatives:
            remaining = num_negatives - len(negatives)
            used_nodes = {node for node, _ in negatives}
            
            available_hop5 = [n for n in hop5_nodes if n not in used_nodes]
            if available_hop5:
                additional = min(remaining, len(available_hop5))
                sampled = random.sample(available_hop5, additional)
                negatives.extend([(node, 5) for node in sampled])
                remaining -= additional
                used_nodes.update(sampled)
            
            if remaining > 0:
                all_nodes = set(range(self.data.num_nodes))
                neighbors = set(graph.neighbors(source_node))
                candidates = list(all_nodes - neighbors - {source_node} - used_nodes)
                if candidates:
                    additional = min(remaining, len(candidates))
                    sampled = random.sample(candidates, additional)
                    negatives.extend([(node, -1) for node in sampled])
        
        return negatives[:num_negatives]

    def select_rejected_candidate_by_hop_probability(self, wrong_choices_hop_info):
        """Configuration parameters"""
        if not wrong_choices_hop_info:
            return None
            
        candidates = []
        probabilities = []
        
        for node, hop_dist in wrong_choices_hop_info:
            candidates.append((node, hop_dist))
            
            if hop_dist == 2:
                prob = self.config.hop2_rejected_prob
            elif hop_dist == 3:
                prob = self.config.hop3_rejected_prob
            elif hop_dist == 4:
                prob = self.config.hop4_rejected_prob
            elif hop_dist == 5:
                prob = 0.1  # 5-hop
            else:
                prob = 0.05
                
            probabilities.append(prob)
        
        total_prob = sum(probabilities)
        if total_prob > 0:
            probabilities = [p / total_prob for p in probabilities]
        else:
            probabilities = [1.0 / len(candidates)] * len(candidates)
        
        selected_idx = np.random.choice(len(candidates), p=probabilities)
        return candidates[selected_idx]

    def _generate_single_mc_sample(self, source_node, target_node, graph, split_type):
        """Configuration parameters"""
        
        neighbors = list(graph.neighbors(source_node))
        if target_node not in neighbors:
            return None
            
        wrong_candidates = self.sample_hop_based_negatives(
            source_node, 
            self.config.num_choices - 1,
            graph
        )
        
        if len(wrong_candidates) < self.config.num_choices - 1:
            return None
            
        wrong_choices = [node for node, hop_dist in wrong_candidates[:self.config.num_choices-1]]
        
        choices = [target_node] + wrong_choices
        random.shuffle(choices)
        correct_idx = choices.index(target_node)
        
        prompt, response = self.create_multiple_choice_prompt(source_node, choices, correct_idx, split_type != "test")
        
        sample = {
            "conversations": [
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": response}
            ],
            "source_node": int(source_node),
            "choices": [int(c) for c in choices],
            "correct_idx": correct_idx,
            "correct_node": int(target_node),
            "wrong_choices_hop_info": [(int(node), hop) for node, hop in wrong_candidates[:self.config.num_choices-1]],
            "split": split_type
        }
        
        return sample

    def split_edges(self):
        """Configuration parameters"""
        all_edges = list(self.G.edges())
        random.shuffle(all_edges)
        
        if self.config.num_samples > 0 and self.config.num_samples < len(all_edges):
            all_edges = all_edges[:self.config.num_samples]
        
        train_size = int(len(all_edges) * self.config.train_ratio)
        val_size = int(len(all_edges) * self.config.val_ratio)
        
        train_edges = all_edges[:train_size]
        val_edges = all_edges[train_size:train_size + val_size]
        test_edges = all_edges[train_size + val_size:]
        
        self.train_G = self.G.copy()
        self.train_G.remove_edges_from(val_edges + test_edges)
        
        self.val_G = self.G.copy()
        self.val_G.remove_edges_from(test_edges)
        
        
        largest_cc = max(nx.connected_components(self.train_G), key=len)
        if len(largest_cc) < self.train_G.number_of_nodes() * 0.9:
            print(f"Warning: Graph is disconnected, largest component has {len(largest_cc)} nodes"
                  f"({len(largest_cc)/self.train_G.number_of_nodes()*100:.1f}%)")
        
        print(f" {len(train_edges)} ,  {len(val_edges)} ,  {len(test_edges)} ")
        print(f" {len(train_edges)/len(all_edges):.2f} : {len(val_edges)/len(all_edges):.2f} : {len(test_edges)/len(all_edges):.2f}")
        
        return train_edges, val_edges, test_edges

    def sample_negative_edges(self, node, num_negatives, graph=None):
        """Configuration parameters"""
        if graph is None:
            graph = self.train_G
            
        negatives = []
        all_nodes = set(range(self.data.num_nodes))
        existing_neighbors = set(graph.neighbors(node))
        existing_neighbors.add(node)
        
        if self.config.negative_sampling_strategy == 'random':
            candidates = list(all_nodes - existing_neighbors)
            if len(candidates) >= num_negatives:
                negatives = random.sample(candidates, num_negatives)
                
        elif self.config.negative_sampling_strategy == '2hop':
            two_hop_neighbors = set()
            for neighbor in graph.neighbors(node):
                two_hop_neighbors.update(graph.neighbors(neighbor))
            two_hop_neighbors -= existing_neighbors
            two_hop_neighbors.discard(node)
            
            candidates = list(two_hop_neighbors)
            if len(candidates) >= num_negatives:
                negatives = random.sample(candidates, num_negatives)
            else:
                negatives = candidates
                remaining = num_negatives - len(negatives)
                other_candidates = list(all_nodes - existing_neighbors - two_hop_neighbors)
                if other_candidates and remaining > 0:
                    negatives.extend(random.sample(other_candidates, min(remaining, len(other_candidates))))
                    
        elif self.config.negative_sampling_strategy == 'mixed':
            num_2hop = int(num_negatives * self.config.mixed_2hop_ratio)
            num_random = num_negatives - num_2hop
            
            two_hop_neighbors = set()
            for neighbor in graph.neighbors(node):
                two_hop_neighbors.update(graph.neighbors(neighbor))
            two_hop_neighbors -= existing_neighbors
            two_hop_neighbors.discard(node)
            
            candidates_2hop = list(two_hop_neighbors)
            if candidates_2hop:
                negatives_2hop = random.sample(candidates_2hop, min(num_2hop, len(candidates_2hop)))
                negatives.extend(negatives_2hop)
            
            remaining = num_negatives - len(negatives)
            if remaining > 0:
                candidates_random = list(all_nodes - existing_neighbors - set(negatives))
                if candidates_random:
                    negatives_random = random.sample(candidates_random, min(remaining, len(candidates_random)))
                    negatives.extend(negatives_random)
                    
        return negatives

    def get_node_neighborhood(self, node, graph=None):
        """Configuration parameters"""
        if graph is None:
            graph = self.train_G
            
        neighborhood = {0: [node]}  # 0-hop
        visited = {node}
        
        for hop in range(1, self.config.neighborhood_hops + 1):
            current_hop_neighbors = []
            for n in neighborhood[hop-1]:
                neighbors = list(graph.neighbors(n))
                unvisited_neighbors = [nb for nb in neighbors if nb not in visited]
                if len(unvisited_neighbors) > self.config.max_neighbors_per_hop:
                    unvisited_neighbors = random.sample(unvisited_neighbors, self.config.max_neighbors_per_hop)
                current_hop_neighbors.extend(unvisited_neighbors)
                visited.update(unvisited_neighbors)
            
            if current_hop_neighbors:
                neighborhood[hop] = list(set(current_hop_neighbors))
            else:
                break
                
        return neighborhood

    def _format_neighborhood(self, neighborhood):
        """Configuration parameters"""
        desc_parts = []
        for hop, nodes in neighborhood.items():
            if hop == 0:
                continue
            if nodes:
                neighbor_titles = []
                for n in nodes[:3]:
                    paper_id = self.nodeid2paperid[n]
                    if paper_id in self.paper_info_dict:
                        neighbor_titles.append(f"'{self.paper_info_dict[paper_id]['title']}'")
                
                if neighbor_titles:
                    hop_desc = f"{hop}-hop: {', '.join(neighbor_titles)}"
                    if len(nodes) > 3:
                        hop_desc += f" and {len(nodes)-3} more papers"
                    desc_parts.append(hop_desc)
        
        return "; ".join(desc_parts) if desc_parts else "No direct citations found"

    def create_link_prediction_prompt(self, source_node, target_node, link_exists, is_training=True):
        """Configuration parameters"""
        source_item = self.paper_info_dict[self.nodeid2paperid[source_node]]
        target_item = self.paper_info_dict[self.nodeid2paperid[target_node]]
        
        dataset_type = self.dataset_type
        
        if self.config.prompt_style == 'binary':
            prompt = self._create_binary_prompt(source_item, target_item, dataset_type)
            
            if link_exists:
                response = "Yes"
            else:
                response = "No"
                
        return prompt, response
    
    def _create_binary_prompt(self, source_item, target_item, dataset_type):
        """Configuration parameters"""
        if dataset_type == 'academic':
            return f"""Given two academic papers, predict whether they have a citation relationship.

Paper A: '{source_item['title']}'
Abstract: {source_item['abstract']}

Paper B: '{target_item['title']}'
Abstract: {target_item['abstract']}

Do these papers have a citation relationship? Answer 'Yes' or 'No'."""

        else:
            return f"""Given two items from a network, predict whether they are connected or related.

Item A: '{source_item['title']}'
Description: {source_item['abstract']}

Item B: '{target_item['title']}'
Description: {target_item['abstract']}

Are these items connected or related? Answer 'Yes' or 'No'."""

    def create_multiple_choice_prompt(self, source_node, choices, correct_idx, is_training=True):
        """Configuration parameters"""
        source_item = self.paper_info_dict[self.nodeid2paperid[source_node]]
        
        dataset_type = self.dataset_type
        
        options = []
        for i, choice_node in enumerate(choices):
            choice_item = self.paper_info_dict[self.nodeid2paperid[choice_node]]
            
            if self.config.choice_format == 'ABCD':
                option_label = chr(65 + i)  # A, B, C, D...
            else:
                option_label = str(i + 1)
            
            if dataset_type == 'academic':
                option_text = f"{option_label}. '{choice_item['title']}'\nAbstract: {choice_item['abstract']}"
            else:
                option_text = f"{option_label}. '{choice_item['title']}'\nDescription: {choice_item['abstract']}"
            
            options.append(option_text)
        
        options_text = "\n\n".join(options)
        
        prompt = self._create_multiple_choice_prompt_by_type(source_item, options_text, dataset_type)
        
        if self.config.response_format == 'letter':
            if self.config.choice_format == 'ABCD':
                response = chr(65 + correct_idx)  # A, B, C, D...
            else:
                response = str(correct_idx + 1)
        else:  # 'content'
            correct_item = self.paper_info_dict[self.nodeid2paperid[choices[correct_idx]]]
            if dataset_type == 'academic':
                response = f"'{correct_item['title']}'\nAbstract: {correct_item['abstract']}"
            else:
                response = f"'{correct_item['title']}'\nDescription: {correct_item['abstract']}"
        
        return prompt, response
    
    def _create_multiple_choice_prompt_by_type(self, source_item, options_text, dataset_type):
        """Configuration parameters"""
        if self.config.response_format == 'letter':
            if self.config.choice_format == 'ABCD':
                instruction_suffix = "Answer with the letter (A, B, C, or D) of your choice."
            else:
                instruction_suffix = "Answer with the number (1, 2, 3, or 4) of your choice."
        else:  # 'content'
            if dataset_type == 'academic':
                instruction_suffix = "Provide your answer by reproducing the title and abstract of the selected paper."
            else:
                instruction_suffix = "Provide your answer by reproducing the title and description of the selected item."
        
        if dataset_type == 'academic':
            return f"""Given a source paper and multiple candidate papers, identify which candidate paper is most likely to have a citation relationship with the source paper.

Source Paper: '{source_item['title']}'
Abstract: {source_item['abstract']}

Candidate Papers:
{options_text}

Which candidate paper is most likely to be cited by or cite the source paper? {instruction_suffix}"""

        else:
            return f"""Given a source item and multiple candidate items from a network, identify which candidate item is most likely to be connected or related to the source item.

Source Item: '{source_item['title']}'
Description: {source_item['abstract']}

Candidate Items:
{options_text}

Which candidate item is most likely to be connected or related to the source item? {instruction_suffix}"""

    def generate_link_prediction_data(self):
        """Configuration parameters"""
        if self.config.prompt_style == 'multiple_choice':
            print("\nLiPO (+)...")
            train_data, val_data, test_data = self._generate_lipo_multiple_choice_data()
        else:
            raise ValueError("HopRank only supports multiple_choice format")
            
        return train_data, val_data, test_data
    
    def _generate_lipo_multiple_choice_data(self):
        """Configuration parameters"""
        train_edges, val_edges, test_edges = self.split_edges()
        
        train_samples = []
        val_samples = []
        test_samples = []
        
        for edge in tqdm(train_edges, desc="Generating HopRank training data (bidirectional)"):
            node_a, node_b = edge
            
            sample_1 = self._generate_single_lipo_sample(node_a, node_b, self.G, "train")
            if sample_1:
                train_samples.append(sample_1)
            
            sample_2 = self._generate_single_lipo_sample(node_b, node_a, self.G, "train")
            if sample_2:
                train_samples.append(sample_2)
        
        for edge in tqdm(val_edges, desc="Generating HopRank validation data (bidirectional)"):
            node_a, node_b = edge
            
            sample_1 = self._generate_single_lipo_sample(node_a, node_b, self.G, "val")
            if sample_1:
                val_samples.append(sample_1)
            
            sample_2 = self._generate_single_lipo_sample(node_b, node_a, self.G, "val")
            if sample_2:
                val_samples.append(sample_2)
        
        for edge in tqdm(test_edges, desc="Generating HopRank test data (bidirectional)"):
            node_a, node_b = edge
            
            sample_1 = self._generate_single_lipo_sample(node_a, node_b, self.G, "test")
            if sample_1:
                test_samples.append(sample_1)
            
            sample_2 = self._generate_single_lipo_sample(node_b, node_a, self.G, "test")
            if sample_2:
                test_samples.append(sample_2)
                
        return train_samples, val_samples, test_samples
    
    def _generate_single_lipo_sample(self, source_node, target_node, graph, split_type):
        """Configuration parameters"""
        
        neighbors = list(graph.neighbors(source_node))
        if target_node not in neighbors:
            return None
            
        wrong_candidates = self.sample_hop_based_negatives(
            source_node, 
            self.config.num_choices - 1,
            graph
        )
        
        if len(wrong_candidates) < self.config.num_choices - 1:
            return None
        
        wrong_choices = [node for node, hop_dist in wrong_candidates[:self.config.num_choices-1]]
        choices = [target_node] + wrong_choices
        random.shuffle(choices)
        correct_idx = choices.index(target_node)
        
        prompt, _ = self.create_multiple_choice_prompt(source_node, choices, correct_idx, split_type != "test")
        
        chosen_response = self._get_choice_response(target_node, split_type != "test")
        chosen_meta = {"hop": 1, "psi": 1.0}  # chosen1-hoppsi=1.0
        
        rejected_list = []
        for choice_node in wrong_choices:
            hop_dist = None
            for node, hop in wrong_candidates:
                if node == choice_node:
                    hop_dist = hop
                    break
            if hop_dist is None:
                hop_dist = -1
            
            if hop_dist == 2:
                psi = 0.5
            elif hop_dist == 3:
                psi = 0.33
            elif hop_dist == 4:
                psi = 0.25
            elif hop_dist == 5:
                psi = 0.2
            else:
                psi = 0.1  # psi
            
            rejected_response = self._get_choice_response(choice_node, split_type != "test")
            rejected_meta = {"hop": hop_dist, "psi": psi}
            
            rejected_list.append({
                "from": "gpt",
                "value": rejected_response,
                "hop": hop_dist,
                "psi": psi
            })
        
        lipo_sample = {
            "conversations": [
                {
                    "from": "human", 
                    "value": prompt
                }
            ],
            "chosen": {
                "from": "gpt",
                "value": chosen_response,
                "hop": 1,
                "psi": 1.0
            },
            "rejected_list": rejected_list,
            "n_rejected": len(rejected_list),
            "source_node": int(source_node),
            "choices": [int(c) for c in choices],
            "correct_idx": correct_idx,
            "correct_node": int(target_node),
            "wrong_choices_hop_info": [(int(node), hop) for node, hop in wrong_candidates[:self.config.num_choices-1]],
            "split": split_type
        }
        
        return lipo_sample
    
    def _get_choice_response(self, choice_node, is_training=True):
        """Configuration parameters"""
        choice_item = self.paper_info_dict[self.nodeid2paperid[choice_node]]
        dataset_type = self.dataset_type
        
        if self.config.response_format == 'content':
            if dataset_type == 'academic':
                return f"'{choice_item['title']}'\nAbstract: {choice_item['abstract']}"
            else:
                return f"'{choice_item['title']}'\nDescription: {choice_item['abstract']}"
        elif self.config.response_format == 'title':
            return choice_item['title']
        else:
            return "A"

    def _generate_samples(self, positive_edges, split_type="train", graph=None, desc="Generating samples"):
        """Configuration parameters"""
        if graph is None:
            graph = self.train_G
            
        if len(positive_edges) < self.config.num_processes * 2 or self.config.num_processes == 1:
            return self._generate_samples_single_process(positive_edges, split_type, graph, desc)
        
        print(f"Using {self.config.num_processes} processes...")
        
        generator_data = (
            self.config,
            self.nodeid2paperid,
            self.paper_info_dict,
            self.dataset_type,
            self.features,
            self.data.num_nodes
        )
        
        graph_edges = list(graph.edges())
        
        edge_data_list = []
        for idx, edge in enumerate(positive_edges):
            edge_data_list.append((edge, split_type, graph_edges, idx))
        
        with mp.Pool(processes=self.config.num_processes) as pool:
            worker_func = partial(process_edge_worker, generator_data=generator_data)
            
            results = []
            for result in tqdm(
                pool.imap(worker_func, edge_data_list), 
                total=len(edge_data_list),
                desc=desc
            ):
                results.extend(result)
        
        if hasattr(self.data, 'y'):
            for sample in results:
                sample["source_label"] = int(self.data.y[sample["source_node"]])
                sample["target_label"] = int(self.data.y[sample["target_node"]])
        
        return results
    
    def _generate_samples_single_process(self, positive_edges, split_type="train", graph=None, desc="Generating samples"):
        """Configuration parameters"""
        if graph is None:
            graph = self.train_G
            
        samples = []
        
        for edge in tqdm(positive_edges, desc=desc):
            source, target = edge
            
            prompt, response = self.create_link_prediction_prompt(source, target, True, split_type != "test")
            positive_sample = {
                "conversations": [
                    {"from": "human", "value": prompt},
                    {"from": "gpt", "value": response}
                ],
                "source_node": int(source),
                "target_node": int(target),
                "link_exists": True,
                "source_paper_id": self.nodeid2paperid[source],
                "target_paper_id": self.nodeid2paperid[target],
                "split": split_type
            }
            
            if hasattr(self.data, 'y'):
                positive_sample["source_label"] = int(self.data.y[source])
                positive_sample["target_label"] = int(self.data.y[target])
                
            samples.append(positive_sample)
            
            negative_targets = self.sample_negative_edges(
                source, 
                self.config.num_negatives_per_positive,
                graph=graph
            )
            
            for neg_target in negative_targets:
                prompt, response = self.create_link_prediction_prompt(source, neg_target, False, split_type != "test")
                negative_sample = {
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {"from": "gpt", "value": response}
                    ],
                    "source_node": int(source),
                    "target_node": int(neg_target),
                    "link_exists": False,
                    "source_paper_id": self.nodeid2paperid[source],
                    "target_paper_id": self.nodeid2paperid[neg_target],
                    "split": split_type
                }
                
                if hasattr(self.data, 'y'):
                    negative_sample["source_label"] = int(self.data.y[source])
                    negative_sample["target_label"] = int(self.data.y[neg_target])
                    
                samples.append(negative_sample)
                
        return samples
    
    def _generate_multiple_choice_data(self):
        """Configuration parameters"""
        train_edges, val_edges, test_edges = self.split_edges()
        
        train_samples = []
        val_samples = []
        test_samples = []
        
        for edge in tqdm(train_edges, desc="Generating training multiple choice (bidirectional)"):
            node_a, node_b = edge
            
            sample_1 = self._generate_single_mc_sample(node_a, node_b, self.G, "train")
            if sample_1:
                train_samples.append(sample_1)
            
            sample_2 = self._generate_single_mc_sample(node_b, node_a, self.G, "train")
            if sample_2:
                train_samples.append(sample_2)
            
        for edge in tqdm(val_edges, desc="Generating validation multiple choice (bidirectional)"):
            node_a, node_b = edge
            
            sample_1 = self._generate_single_mc_sample(node_a, node_b, self.G, "val")
            if sample_1:
                val_samples.append(sample_1)
            
            sample_2 = self._generate_single_mc_sample(node_b, node_a, self.G, "val")
            if sample_2:
                val_samples.append(sample_2)
            
        for edge in tqdm(test_edges, desc="Generating test multiple choice (bidirectional)"):
            node_a, node_b = edge
            
            sample_1 = self._generate_single_mc_sample(node_a, node_b, self.G, "test")
            if sample_1:
                test_samples.append(sample_1)
            
            sample_2 = self._generate_single_mc_sample(node_b, node_a, self.G, "test")
            if sample_2:
                test_samples.append(sample_2)
            
        return train_samples, val_samples, test_samples

    def save_data(self, train_data, val_data, test_data):
        """Configuration parameters"""
        os.makedirs(self.config.save_path, exist_ok=True)
        
        all_data = train_data + val_data + test_data
        
        sft_file = os.path.join(self.config.save_path, "link_prediction_sft.json")
        with open(sft_file, 'w', encoding='utf-8') as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)
            
        train_file = os.path.join(self.config.save_path, "link_prediction_train.json")
        val_file = os.path.join(self.config.save_path, "link_prediction_val.json")
        test_file = os.path.join(self.config.save_path, "link_prediction_test.json")
        
        with open(train_file, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, indent=2, ensure_ascii=False)
            
        with open(val_file, 'w', encoding='utf-8') as f:
            json.dump(val_data, f, indent=2, ensure_ascii=False)
            
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, indent=2, ensure_ascii=False)
            
        rejected_hop_stats = {"2-hop": 0, "3-hop": 0, "4-hop": 0, "5-hop": 0, "random": 0}
        psi_stats = {"1.0": 0, "0.5": 0, "0.33": 0, "0.25": 0, "0.2": 0, "0.1": 0}
        total_rejected_count = 0
        
        for sample in all_data:
            if "rejected_list" in sample:
                for rejected in sample["rejected_list"]:
                    hop_dist = rejected.get("hop", -1)
                    psi_val = rejected.get("psi", 0.1)
                    total_rejected_count += 1
                    
                    if hop_dist == 2:
                        rejected_hop_stats["2-hop"] += 1
                    elif hop_dist == 3:
                        rejected_hop_stats["3-hop"] += 1
                    elif hop_dist == 4:
                        rejected_hop_stats["4-hop"] += 1
                    elif hop_dist == 5:
                        rejected_hop_stats["5-hop"] += 1
                    else:
                        rejected_hop_stats["random"] += 1
                    
                    psi_key = str(psi_val)
                    if psi_key in psi_stats:
                        psi_stats[psi_key] += 1
        
        stats = {
            "dataset": self.config.dataset_name,
            "format": "HopRank_MultipleChoice_HopMetadata_Bidirectional",
            "total_samples": len(all_data),
            "train_samples": len(train_data),
            "val_samples": len(val_data),
            "test_samples": len(test_data),
            "total_rejected_options": total_rejected_count,
            "num_choices": self.config.num_choices,
            "prompt_style": self.config.prompt_style,
            "response_format": self.config.response_format,
            "choice_format": self.config.choice_format,
            "bidirectional_edges": True,
            "listwise_format": True,
            "rejected_hop_distribution": rejected_hop_stats,
            "psi_value_distribution": psi_stats,
            "hop_to_psi_mapping": {
                "1-hop": 1.0,
                "2-hop": 0.5,
                "3-hop": 0.33,
                "4-hop": 0.25,
                "5-hop": 0.2,
                "random": 0.1
            },
            "train_ratio": self.config.train_ratio,
            "val_ratio": self.config.val_ratio,
            "test_ratio": self.config.test_ratio,
            "description": "SFT data for HopRank listwise preference learning with hop and psi metadata"
        }
        
        stats_file = os.path.join(self.config.save_path, "stats.json")
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
            
        print(f"\nData saved successfully!")
        print(f"All data: {sft_file}")
        print(f" {train_file}")
        print(f" {val_file}")
        print(f" {test_file}")
        print(f" {stats_file}")
        print(f"\nStatistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")


def parse_args():
    """Configuration parameters"""
    parser = argparse.ArgumentParser(description='Link Prediction Data Generator')
    
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name(s). Use comma-separated list for multiple datasets. '
                             'Available: cora, citeseer, pubmed')
    
    parser.add_argument('--data-root', type=str, 
                        default='./dataset/',
                        help='Root directory for datasets')
    parser.add_argument('--save-dir', type=str, 
                        default='./data/link_prediction',
                        help='Directory to save results')
    
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='Training set ratio (default: 0.8)')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                        help='Validation set ratio (default: 0.1)')
    parser.add_argument('--num-samples', type=int, default=-1,
                        help='Number of edges to sample, -1 for all (default: -1)')
    
    parser.add_argument('--hop2-rejected-prob', type=float, default=0.5,
                        help='Weight for 2-hop in HopRank metadata (default: 0.5 for 4-choice)')
    parser.add_argument('--hop3-rejected-prob', type=float, default=0.3,
                        help='Weight for 3-hop in HopRank metadata (default: 0.3 for 4-choice)')
    parser.add_argument('--hop4-rejected-prob', type=float, default=0.2,
                        help='Weight for 4-hop in HopRank metadata (default: 0.2 for 4-choice)')
    
    parser.add_argument('--use-llama-embeddings', action='store_true',
                        help='Use LLaMA embeddings for node features')
    parser.add_argument('--embedding-dir', type=str, default='node_embeddings',
                        help='Directory containing node embeddings')
    
    parser.add_argument('--prompt-style', type=str, default='binary',
                        choices=['binary', 'multiple_choice'],
                        help='Prompt style (default: binary)')
    parser.add_argument('--num-choices', type=int, default=4,
                        help='Number of choices for multiple choice questions (default: 4)')
    parser.add_argument('--response-format', type=str, default='letter',
                        choices=['letter', 'content', 'title'],
                        help='Response format for multiple choice: letter (A/B/C/D) or content (full text) (default: letter)')
    parser.add_argument('--choice-format', type=str, default='ABCD',
                        choices=['ABCD', '1234'],
                        help='Choice format: ABCD or 1234 (default: ABCD)')
    
    parser.add_argument('--include-neighborhood', action='store_true',
                        help='Include neighborhood information')
    parser.add_argument('--neighborhood-hops', type=int, default=2,
                        help='Number of hops for neighborhood (default: 2)')
    parser.add_argument('--max-neighbors-per-hop', type=int, default=5,
                        help='Maximum neighbors per hop (default: 5)')
    
    parser.add_argument('--num-processes', type=int, default=4,
                        help='Number of processes for parallel generation (-1 for all CPUs, default: 4)')
    
    parser.set_defaults(use_llama_embeddings=False)
    
    return parser.parse_args()


def validate_datasets(dataset_names):
    valid_datasets = ['cora', 'citeseer', 'pubmed']
    
    invalid_datasets = [name for name in dataset_names if name not in valid_datasets]
    if invalid_datasets:
        print(f"Error: Invalid datasets: {invalid_datasets}")
        print(f"Valid datasets: {valid_datasets}")
        return False
    return True


def process_single_dataset(dataset_name, args):
    """Configuration parameters"""
    print(f"\n{'='*60}")
    print(f" {dataset_name}")
    print(f"{'='*60}")
    
    try:
        args_copy = argparse.Namespace(**vars(args))
        args_copy.dataset = dataset_name
        config = LinkPredictionConfig.from_args(args_copy)
        
        print(f" {config}")
        print(f" {config.num_processes}")
        
        generator = LinkPredictionGenerator(config)
        
        train_data, val_data, test_data = generator.generate_link_prediction_data()
        
        generator.save_data(train_data, val_data, test_data)
        
        print(f"\n✓ Dataset {dataset_name} completed successfully")
        return True
        
    except Exception as e:
        print(f"\n✗ Dataset {dataset_name} failed: {str(e)}")
        return False


def main():
    """Configuration parameters"""
    args = parse_args()
    
    dataset_names = [name.strip() for name in args.dataset.split(',')]
    
    if not validate_datasets(dataset_names):
        return
    
    print(f"Processing {len(dataset_names)} datasets: {dataset_names}")
    
    successful_datasets = []
    failed_datasets = []
    
    for i, dataset_name in enumerate(dataset_names, 1):
        print(f"\nProgress: {i}/{len(dataset_names)}")
        
        success = process_single_dataset(dataset_name, args)
        if success:
            successful_datasets.append(dataset_name)
        else:
            failed_datasets.append(dataset_name)
    
    print(f"\n{'='*60}")
    print("All processing complete!")
    print(f"{'='*60}")
    print(f" {len(successful_datasets)} ")
    if successful_datasets:
        print(f"  ✓ {successful_datasets}")
    
    if failed_datasets:
        print(f" {len(failed_datasets)} ")
        print(f"  ✗ {failed_datasets}")
    else:
        print("All datasets processed successfully!")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()