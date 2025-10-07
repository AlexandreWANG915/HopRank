import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import json
import os
import argparse
import numpy as np
import random
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
import networkx as nx
from sklearn.metrics import f1_score, accuracy_score
from collections import defaultdict

# Cora
cora_categories = {
    0: "Case_Based",
    1: "Genetic_Algorithms", 
    2: "Neural_Networks",
    3: "Probabilistic_Methods",
    4: "Reinforcement_Learning",
    5: "Rule_Learning",
    6: "Theory"
}

def parse_cora():
    """Cora"""
    path = './dataset/dataset/cora_orig/cora'
    idx_features_labels = np.genfromtxt(
        "{}.content".format(path), dtype=np.dtype(str))
    data_X = idx_features_labels[:, 1:-1].astype(np.float32)
    labels = idx_features_labels[:, -1]
    class_map = {x: i for i, x in enumerate(['Case_Based', 'Genetic_Algorithms', 'Neural_Networks',
                                           'Probabilistic_Methods', 'Reinforcement_Learning', 'Rule_Learning', 'Theory'])}
    data_Y = np.array([class_map[l] for l in labels])
    data_citeid = idx_features_labels[:, 0]
    idx = np.array(data_citeid, dtype=np.dtype(str))
    idx_map = {j: i for i, j in enumerate(idx)}
    edges_unordered = np.genfromtxt(
        "{}.cites".format(path), dtype=np.dtype(str))
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten()))).reshape(
        edges_unordered.shape)
    data_edges = np.array(edges[~(edges == None).max(1)], dtype='int')
    data_edges = np.vstack((data_edges, np.fliplr(data_edges)))
    return data_X, data_Y, data_citeid, np.unique(data_edges, axis=0).transpose()

def get_raw_text_cora(use_text=True, seed=0):
    """cora"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    data_X, data_Y, data_citeid, data_edges = parse_cora()

    data_name = 'cora'
    dataset = Planetoid('dataset', data_name, transform=T.NormalizeFeatures())
    data = dataset[0]

    # PyG
    data.x = torch.tensor(data_X).float()
    data.edge_index = torch.tensor(data_edges).long()
    data.y = torch.tensor(data_Y).long()
    data.num_nodes = len(data_Y)

    if not use_text:
        return data, None

    with open('./dataset/dataset/cora_orig/mccallum/cora/papers') as f:
        lines = f.readlines()
    pid_filename = {}
    for line in lines:
        pid = line.split('\t')[0]
        fn = line.split('\t')[1]
        pid_filename[pid] = fn

    path = './dataset/dataset/cora_orig/mccallum/cora/extractions/'
    text = []
    for pid in data_citeid:  # data_citeid
        fn = pid_filename[pid]
        with open(path+fn) as f:
            lines = f.read().splitlines()

        for line in lines:
            if 'Title:' in line:
                ti = line
            if 'Abstract:' in line:
                ab = line
        text.append(ti+'\n'+ab)
    
    node_id = np.arange(data.num_nodes)
    np.random.seed(seed)
    np.random.shuffle(node_id)

    data.train_id = np.sort(node_id[:int(data.num_nodes * 0.6)])
    data.val_id = np.sort(node_id[int(data.num_nodes * 0.6):int(data.num_nodes * 0.8)])
    data.test_id = np.sort(node_id[int(data.num_nodes * 0.8):])

    data.train_mask = torch.tensor([x in data.train_id for x in range(data.num_nodes)])
    data.val_mask = torch.tensor([x in data.val_id for x in range(data.num_nodes)])
    data.test_mask = torch.tensor([x in data.test_id for x in range(data.num_nodes)])

    return data, text

def get_khop_neighbors(data, node_idx, k=1, bidirectional=True):
    """k-hop
    
    Args:
        data: PyG
        node_idx: 
        k: hop
        bidirectional: 
    
    Returns:
        list: k-hop
    """
    # NetworkX
    edges = data.edge_index.numpy().T
    if bidirectional:
        G = nx.Graph()
    else:
        G = nx.DiGraph()
    G.add_edges_from(edges)
    
    # k-hop
    neighbors = set()
    current_nodes = {node_idx}
    current_hop = 0
    
    # NetworkX
    distances = nx.single_source_shortest_path_length(G, node_idx)
    
    # k-hop
    for node, dist in distances.items():
        if 0 < dist <= k:  # (dist=0)
            neighbors.add(node)
    
    return list(neighbors)

def get_most_similar_neighbors(data, node_idx, neighbors, top_k=-1):
    """k
    
    Args:
        data: PyG
        node_idx: 
        neighbors: 
        top_k: ，-1
    
    Returns:
        list of (neighbor_idx, similarity)
    """
    if not neighbors:
        return []
    
    current_features = data.x[node_idx].numpy()
    
    similarities = []
    for neighbor in neighbors:
        neighbor_features = data.x[neighbor].numpy()
        similarity = np.dot(current_features, neighbor_features) / (
            np.linalg.norm(current_features) * np.linalg.norm(neighbor_features)
        )
        similarities.append((neighbor, similarity))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    if top_k == -1 or top_k >= len(similarities):
        return similarities
    return similarities[:top_k]

def get_train_examples(data, text_data, node_idx, top_k=3, train_ratio=1.0, seed=42, use_similarity=True):
    """
    
    Args:
        data: PyG
        text_data: 
        node_idx: 
        top_k: 
        train_ratio:  (0.01, 0.1, 1.0)
        seed: 
        use_similarity: ，False
    
    Returns:
        list of (text, label, similarity)
    """
    np.random.seed(seed)
    
    train_indices = data.train_id
    num_train_samples = int(len(train_indices) * train_ratio)
    if num_train_samples < top_k:
        print(f"Warning: requested {top_k} examples but only have {num_train_samples} samples")
        top_k = num_train_samples
    
    sampled_indices = np.random.choice(
        train_indices, 
        size=num_train_samples, 
        replace=False
    )
    
    if use_similarity:
        current_features = data.x[node_idx].numpy()
        similarities = []
        for train_idx in sampled_indices:
            train_features = data.x[train_idx].numpy()
            similarity = np.dot(current_features, train_features) / (
                np.linalg.norm(current_features) * np.linalg.norm(train_features)
            )
            similarities.append((train_idx, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        selected_examples = similarities[:top_k]
    else:
        selected_indices = np.random.choice(sampled_indices, size=top_k, replace=False)
        selected_examples = [(idx, 1.0) for idx in selected_indices]
    
    return [
        (text_data[idx], data.y[idx].item(), sim)
        for idx, sim in selected_examples
    ]

def create_chat_message(context, khop_info=None, train_examples=None, use_cot=False):
    """，Chain-of-Thought
    
    Args:
        context: 
        khop_info: k-hop，(, )
        train_examples: ，(, , )
        use_cot: Chain-of-Thought
    """
    categories_list = ", ".join([f"'{cat}'" for cat in cora_categories.values()])
    
    sys_prompt = f"You are an AI trained to categorize academic papers into specific categories based on their abstracts. Your task is to analyze the paper description and identify the most relevant category from the following list: {categories_list}."
    
    if train_examples:
        examples_str = "\nHere are some similar papers from training set with their categories:\n"
        for i, (text, label, sim) in enumerate(train_examples, 1):
            examples_str += f"\nExample {i}:\nContent: {text}\nCategory: {cora_categories[label]}\n"
        sys_prompt += f"\n{examples_str}"
    
    # k-hop（）
    if khop_info:
        neighbors_str = "\nHere are some neighboring papers in the citation graph:\n"
        for i, (text, sim) in enumerate(khop_info, 1):
            neighbors_str += f"\nNeighbor {i}:\nContent: {text}\n"
        sys_prompt += f"\n{neighbors_str}"
    
    if use_cot:
        user_prompt = (
            f"Paper description: {context.strip()}\n"
            f"Please analyze this paper and give me the category. "
            f"Think step by step, but respond only with the final category name (e.g., 'Neural_Networks') without any explanation."
        )
    else:
        user_prompt = f"Paper description: {context.strip()}\nGive me the category of this content. Respond only with the category key (e.g., 'Neural_Networks'), without any additional text or explanation."
    
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt}
    ]

def calculate_metrics(true_labels, pred_labels, num_classes):
    """Accuracy, Macro-F1Micro-F1
    
    Args:
        true_labels: 
        pred_labels: 
        num_classes: 
    
    Returns:
        tuple: (accuracy, macro_f1, micro_f1)
    """
    accuracy = accuracy_score(true_labels, pred_labels)
    
    # Macro-F1Micro-F1
    macro_f1 = f1_score(true_labels, pred_labels, average='macro')
    micro_f1 = f1_score(true_labels, pred_labels, average='micro')
    
    return accuracy, macro_f1, micro_f1

def normalize_category(category):
    """，"""
    category = category.lower().strip()
    category = category.replace('_', ' ')
    return category

def evaluate_model(model, tokenizer, text_data, data, device, args):
    """"""
    results = {}
    true_labels = []
    pred_labels = []
    
    test_idx = data.test_id
    print(f": {len(test_idx)}")
    total_samples = min(len(test_idx), args.run)
    
    gen_config = {
        'max_new_tokens': 512,
        'do_sample': True,
        'temperature': 0.7,
        'top_p': 0.9,
        'num_return_sequences': 1,
        'pad_token_id': tokenizer.eos_token_id,
        'eos_token_id': tokenizer.eos_token_id,
    }
    
    for i, idx in enumerate(tqdm(test_idx[:args.run], desc="")):
        try:
            raw_content = text_data[idx]
            true_label = data.y[idx].item()
            
            # k-hop（）
            khop_info = None
            if args.khop > 0:
                neighbors = get_khop_neighbors(data, idx, k=args.khop, bidirectional=True)
                if neighbors:
                    similar_neighbors = get_most_similar_neighbors(
                        data, idx, neighbors, top_k=args.top_k
                    )
                    if similar_neighbors:
                        khop_info = [
                            (text_data[n_idx], sim)
                            for n_idx, sim in similar_neighbors
                        ]
            
            train_examples = None
            if args.num_train_examples > 0:
                train_examples = get_train_examples(
                    data, text_data, idx, 
                    top_k=args.num_train_examples,
                    train_ratio=args.train_ratio,
                    seed=args.seed,
                    use_similarity=args.use_similarity
                )
            
            messages = create_chat_message(
                raw_content, 
                khop_info=khop_info,
                train_examples=train_examples,
                use_cot=args.use_cot
            )
            
            with torch.no_grad():
                # chat template
                chat_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                inputs = tokenizer(
                    chat_text,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                    add_special_tokens=True,
                    return_attention_mask=True
                ).to(device)
                
                generated_ids = model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    **gen_config
                )
                
                generated_ids = [
                    output_ids[len(input_ids):] 
                    for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
                ]
                
                predicted_category = tokenizer.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                )[0].strip()
            
            results[idx.item()] = {
                "label": true_label,
                "label_category": cora_categories[true_label],
                "predicted_category": predicted_category,
                "raw_content": raw_content
            }
            
            true_labels.append(true_label)
            pred_label = None
            normalized_prediction = normalize_category(predicted_category)
            
            for label, category in cora_categories.items():
                normalized_category = normalize_category(category)
                if normalized_prediction == normalized_category or \
                   normalized_prediction in normalized_category or \
                   normalized_category in normalized_prediction:
                    pred_label = label
                    break
            
            if pred_label is None:
                print(f":  '{predicted_category}' (normalized: '{normalized_prediction}')")
                wrong_labels = [l for l in cora_categories.keys() if l != true_label]
                pred_label = random.choice(wrong_labels)
            
            pred_labels.append(pred_label)
            
            if (i + 1) % 10 == 0:
                current_metrics = calculate_metrics(true_labels, pred_labels, len(cora_categories))
                print(f"\n:")
                print(f"Accuracy: {current_metrics[0]:.4f}")
                print(f"Macro-F1: {current_metrics[1]:.4f}")
                print(f"Micro-F1: {current_metrics[2]:.4f}")
                print(f": {predicted_category} | : {cora_categories[true_label]}")
                
        except Exception as e:
            print(f" {idx} : {str(e)}")
            continue
    
    final_metrics = calculate_metrics(true_labels, pred_labels, len(cora_categories))
    accuracy, macro_f1, micro_f1 = final_metrics
    
    save_dir = 'results'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'zero_shot_results_cora_gpu{args.device}.json')
    
    with open(save_path, 'w') as f:
        json.dump({
            'metrics': {
                'accuracy': accuracy,
                'macro_f1': macro_f1,
                'micro_f1': micro_f1
            },
            'predictions': results
        }, f, indent=2)
    
    return final_metrics, results

def main():
    parser = argparse.ArgumentParser(description='Zero-shot Node Classification for Cora')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run', type=int, default=10000)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--model_path', type=str, default='meta-llama/Meta-Llama-3-8B-Instruct')
    parser.add_argument('--khop', type=int, default=0, 
                        help='Number of hops for neighbor information (0 for no neighbors)')
    parser.add_argument('--top_k', type=int, default=-1,
                        help='Number of most similar neighbors to use (-1 for all)')
    parser.add_argument('--num_train_examples', type=int, default=0,
                        help='Number of similar training examples to use (0 for none)')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Proportion of training set to use (0.01, 0.1, 1.0)')
    parser.add_argument('--use_similarity', action='store_true',
                        help='Use similarity for selecting training examples')
    parser.add_argument('--use_cot', action='store_true',
                        help='Use Chain-of-Thought for selecting training examples')
    args = parser.parse_args()
    
    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    
    try:
        # seed
        data, text_data = get_raw_text_cora(use_text=True, seed=args.seed)
        
        # tokenizer
        base_model_path = "meta-llama/Meta-Llama-3-8B-Instruct"
        checkpoint_path = args.model_path
        
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        try:
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.float16,
                device_map="auto",
                local_files_only=True
            )
        except Exception as e:
            print(f": {str(e)}")
            print("state_dict...")
            
            model = AutoModelForCausalLM.from_pretrained(base_model_path)
            checkpoint = torch.load(
                os.path.join(checkpoint_path, "pytorch_model.bin"),
                map_location="cpu"
            )
            model.load_state_dict(checkpoint, strict=False)
            model = model.to(device).half()
        
        metrics, results = evaluate_model(
            model=model,
            tokenizer=tokenizer,
            text_data=text_data,
            data=data,
            device=device,
            args=args
        )
        
        print("\n:")
        print(f"Accuracy: {metrics[0]:.4f}")
        print(f"Macro-F1: {metrics[1]:.4f}")
        print(f"Micro-F1: {metrics[2]:.4f}")
        
    except Exception as e:
        print(f": {str(e)}")
        raise

if __name__ == "__main__":
    print("Cora...")
    main() 