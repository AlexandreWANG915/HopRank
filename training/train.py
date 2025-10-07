#!/usr/bin/env python3
"""
HopRank Training Script
Handles dataset registration, YAML config generation, and batch training.
"""

import json
import os
import subprocess
import shutil
import time
import argparse
from pathlib import Path
from datetime import datetime


class HopRankTrainer:
    def __init__(self, datasets=None, auto_sft_model=True, hoprank_config=None):
        self.base_dir = "."
        self.datasets = datasets if datasets else ["cora"]
        self.auto_sft_model = auto_sft_model
        self.dataset_info_path = os.path.join(self.base_dir, "data", "dataset_info.json")

        self.hoprank_config = hoprank_config or {}

        self.yaml_output_dir = os.path.join(
            self.base_dir,
            "examples",
            "train_lora",
            "hoprank_batch"
        )

        self.configs = [
            {"type": "mc3_choices_hoprank", "name": "3choice"},
            {"type": "mc4_choices_hoprank", "name": "4choice"}
        ]

        print(f"HopRank Trainer")
        print(f"  Datasets: {', '.join(self.datasets)}")
        print(f"  Base Model: {'Auto-detect SFT' if auto_sft_model else 'Base model'}")
        print(f"  Configurations: {[c['name'] for c in self.configs]}")

    def find_sft_model_path(self, dataset, choice_num):
        if not self.auto_sft_model:
            return "meta-llama/Llama-3.1-8B-Instruct"

        sft_pattern = f"{dataset}_{choice_num}choice_sft"
        sft_path = os.path.join(self.base_dir, "output", "llama3-8b", "lora", sft_pattern)

        if os.path.exists(sft_path) and os.path.isdir(sft_path):
            config_file = os.path.join(sft_path, "config.json")
            if os.path.exists(config_file):
                print(f"  Found SFT model: {sft_pattern}")
                return sft_path

        print(f"  SFT model not found: {sft_pattern}, using base model")
        return "meta-llama/Llama-3.1-8B-Instruct"

    def _generate_config_id(self, config, sft_model_path):
        parts = []

        if "meta-llama" in sft_model_path:
            parts.append("base")
        else:
            parts.append("sft")

        weight_code = ""
        if config["use_difficulty_weight"]:
            weight_code += "H"
        if config["use_position_weight"]:
            weight_code += "P"

        if weight_code:
            parts.append(f"w{weight_code}")
        else:
            parts.append("w0")

        parts.append(f"b{config['pref_beta']}")
        if config['pref_ftx'] > 0:
            parts.append(f"f{config['pref_ftx']}")

        lr_str = f"{config['learning_rate']:.0e}".replace("e-0", "e")
        parts.append(f"lr{lr_str}")

        parts.append(f"e{int(config['num_train_epochs'])}")

        return "_".join(parts)

    def update_dataset_info(self):
        print("Updating dataset_info.json...")

        with open(self.dataset_info_path, 'r') as f:
            dataset_info = json.load(f)

        added_count = 0

        for dataset in self.datasets:
            for config in self.configs:
                config_type = config["type"]

                data_dir = os.path.join(self.base_dir, "data", "link_prediction", dataset, config_type)

                if not os.path.exists(data_dir):
                    print(f"  Data directory not found: {data_dir}")
                    continue

                train_file = os.path.join(data_dir, "link_prediction_train.json")
                val_file = os.path.join(data_dir, "link_prediction_val.json")

                if os.path.exists(train_file) and os.path.exists(val_file):
                    train_dataset_key = f"{dataset}_hoprank_{config_type}"
                    if train_dataset_key not in dataset_info:
                        dataset_info[train_dataset_key] = {
                            "file_name": train_file,
                            "formatting": "sharegpt",
                            "ranking": True,
                            "columns": {
                                "messages": "conversations",
                                "chosen": "chosen",
                                "rejected_list": "rejected_list"
                            }
                        }
                        print(f"  Added train dataset: {train_dataset_key}")
                        added_count += 1

                    val_dataset_key = f"{dataset}_hoprank_{config_type}_val"
                    if val_dataset_key not in dataset_info:
                        dataset_info[val_dataset_key] = {
                            "file_name": val_file,
                            "formatting": "sharegpt",
                            "ranking": True,
                            "columns": {
                                "messages": "conversations",
                                "chosen": "chosen",
                                "rejected_list": "rejected_list"
                            }
                        }
                        print(f"  Added val dataset: {val_dataset_key}")
                        added_count += 1
                else:
                    if not os.path.exists(train_file):
                        print(f"  Train file not found: {train_file}")
                    if not os.path.exists(val_file):
                        print(f"  Val file not found: {val_file}")

        if added_count > 0:
            with open(self.dataset_info_path, 'w') as f:
                json.dump(dataset_info, f, indent=2)
            print(f"Added {added_count} dataset entries")
        else:
            print("No new datasets to add")

        return added_count

    def generate_yaml_configs(self):
        print("Generating YAML configs...")

        os.makedirs(self.yaml_output_dir, exist_ok=True)

        base_config = {
            "trust_remote_code": True,
            "stage": "hoprank",
            "do_train": True,
            "finetuning_type": "lora",
            "lora_target": "all",
            "pref_beta": self.hoprank_config.get("pref_beta", 0.1),
            "pref_loss": "hoprank",
            "pref_ftx": self.hoprank_config.get("pref_ftx", 0.5),
            "use_difficulty_weight": self.hoprank_config.get("use_difficulty_weight", True),
            "use_position_weight": self.hoprank_config.get("use_position_weight", True),
            "difficulty_power": 1.0,
            "min_difficulty_weight": 0.1,
            "position_power": 1.0,
            "log_weights": True,
            "template": "llama3",
            "cutoff_len": 4096,
            "max_samples": 1000000,
            "overwrite_cache": True,
            "preprocessing_num_workers": 16,
            "logging_steps": 10,
            "save_steps": 20,
            "plot_loss": True,
            "overwrite_output_dir": True,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "learning_rate": self.hoprank_config.get("learning_rate", 5e-5),
            "num_train_epochs": self.hoprank_config.get("num_train_epochs", 3.0),
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.1,
            "bf16": True,
            "ddp_timeout": 180000000,
            "per_device_eval_batch_size": 2,
            "eval_strategy": "steps",
            "eval_steps": 20,
            "early_stopping_steps": 8,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "save_total_limit": 1,
            "report_to": "none"
        }

        generated_files = []
        generated_count = 0

        for dataset in self.datasets:
            for config in self.configs:
                config_type = config["type"]
                config_name = config["name"]

                choice_num = config_name.split('choice')[0]

                sft_model_path = self.find_sft_model_path(dataset, choice_num)

                train_dataset_key = f"{dataset}_hoprank_{config_type}"
                val_dataset_key = f"{dataset}_hoprank_{config_type}_val"

                with open(self.dataset_info_path, 'r') as f:
                    dataset_info = json.load(f)

                if train_dataset_key not in dataset_info or val_dataset_key not in dataset_info:
                    print(f"  Dataset not found: {train_dataset_key}")
                    continue

                experiment_config = base_config.copy()
                experiment_config["model_name_or_path"] = sft_model_path
                experiment_config["dataset"] = train_dataset_key
                experiment_config["eval_dataset"] = val_dataset_key

                hoprank_config_id = self._generate_config_id(experiment_config, sft_model_path)

                experiment_config["output_dir"] = f"output/llama3-8b/lora/{dataset}_hoprank_{config_name}_{hoprank_config_id}"
                experiment_config["run_name"] = f"{dataset}_hoprank_{config_name}_{hoprank_config_id}"

                yaml_filename = f"llama3_lora_hoprank_{dataset}_{config_name}_{hoprank_config_id}.yaml"
                yaml_path = os.path.join(self.yaml_output_dir, yaml_filename)

                with open(yaml_path, 'w') as f:
                    f.write("### model\n")
                    f.write(f"model_name_or_path: {experiment_config['model_name_or_path']}\n")
                    f.write(f"trust_remote_code: {experiment_config['trust_remote_code']}\n\n")

                    f.write("### method\n")
                    f.write(f"stage: {experiment_config['stage']}\n")
                    f.write(f"do_train: {experiment_config['do_train']}\n")
                    f.write(f"finetuning_type: {experiment_config['finetuning_type']}\n")
                    f.write(f"lora_target: {experiment_config['lora_target']}\n")
                    f.write(f"pref_beta: {experiment_config['pref_beta']}\n")
                    f.write(f"pref_loss: {experiment_config['pref_loss']}\n")
                    f.write(f"pref_ftx: {experiment_config['pref_ftx']}\n\n")

                    f.write("### hoprank configuration\n")
                    f.write(f"use_difficulty_weight: {experiment_config['use_difficulty_weight']}\n")
                    f.write(f"use_position_weight: {experiment_config['use_position_weight']}\n")
                    f.write(f"difficulty_power: {experiment_config['difficulty_power']}\n")
                    f.write(f"min_difficulty_weight: {experiment_config['min_difficulty_weight']}\n")
                    f.write(f"position_power: {experiment_config['position_power']}\n")
                    f.write(f"log_weights: {experiment_config['log_weights']}\n\n")

                    f.write("### dataset\n")
                    f.write(f"dataset: {experiment_config['dataset']}\n")
                    f.write(f"eval_dataset: {experiment_config['eval_dataset']}\n")
                    f.write(f"template: {experiment_config['template']}\n")
                    f.write(f"cutoff_len: {experiment_config['cutoff_len']}\n")
                    f.write(f"max_samples: {experiment_config['max_samples']}\n")
                    f.write(f"overwrite_cache: {experiment_config['overwrite_cache']}\n")
                    f.write(f"preprocessing_num_workers: {experiment_config['preprocessing_num_workers']}\n\n")

                    f.write("### output\n")
                    f.write(f"output_dir: {experiment_config['output_dir']}\n")
                    f.write(f"logging_steps: {experiment_config['logging_steps']}\n")
                    f.write(f"save_steps: {experiment_config['save_steps']}\n")
                    f.write(f"plot_loss: {experiment_config['plot_loss']}\n")
                    f.write(f"overwrite_output_dir: {experiment_config['overwrite_output_dir']}\n\n")

                    f.write("### train\n")
                    f.write(f"per_device_train_batch_size: {experiment_config['per_device_train_batch_size']}\n")
                    f.write(f"gradient_accumulation_steps: {experiment_config['gradient_accumulation_steps']}\n")
                    f.write(f"learning_rate: {experiment_config['learning_rate']}\n")
                    f.write(f"num_train_epochs: {experiment_config['num_train_epochs']}\n")
                    f.write(f"lr_scheduler_type: {experiment_config['lr_scheduler_type']}\n")
                    f.write(f"warmup_ratio: {experiment_config['warmup_ratio']}\n")
                    f.write(f"bf16: {experiment_config['bf16']}\n")
                    f.write(f"ddp_timeout: {experiment_config['ddp_timeout']}\n\n")

                    f.write("### eval\n")
                    f.write(f"per_device_eval_batch_size: {experiment_config['per_device_eval_batch_size']}\n")
                    f.write(f"eval_strategy: {experiment_config['eval_strategy']}\n")
                    f.write(f"eval_steps: {experiment_config['eval_steps']}\n\n")

                    f.write("### early stopping\n")
                    f.write(f"early_stopping_steps: {experiment_config['early_stopping_steps']}\n")
                    f.write(f"load_best_model_at_end: {experiment_config['load_best_model_at_end']}\n")
                    f.write(f"metric_for_best_model: {experiment_config['metric_for_best_model']}\n")
                    f.write(f"greater_is_better: {experiment_config['greater_is_better']}\n")
                    f.write(f"save_total_limit: {experiment_config['save_total_limit']}\n\n")

                    f.write("### logging\n")
                    f.write(f"report_to: {experiment_config['report_to']}\n")
                    f.write(f"run_name: {experiment_config['run_name']}\n")

                generated_files.append(yaml_path)
                generated_count += 1
                print(f"  Generated: {yaml_filename}")

        print(f"Generated {generated_count} YAML files")
        return generated_files

    def run(self):
        print("=" * 60)
        print("HopRank Training Pipeline")
        print("=" * 60)

        try:
            added_count = self.update_dataset_info()
            if added_count == 0:
                print("All datasets already registered")

            yaml_files = self.generate_yaml_configs()

            print(f"\nGenerated {len(yaml_files)} training configurations")
            print("Use llamafactory-cli to run training")

        except Exception as e:
            print(f"\nError: {str(e)}")


def parse_args():
    parser = argparse.ArgumentParser(description='HopRank Training')

    parser.add_argument('--datasets', type=str, nargs='+',
                        default=['cora'],
                        help='List of datasets')

    parser.add_argument('--auto-sft-model', action='store_true', default=False,
                        help='Auto-find SFT models')

    parser.add_argument('--use-difficulty-weight', type=str, default='true',
                        help='Enable difficulty weight')
    parser.add_argument('--use-position-weight', type=str, default='true',
                        help='Enable position weight')

    parser.add_argument('--pref-beta', type=float, default=0.1,
                        help='Beta parameter')
    parser.add_argument('--pref-ftx', type=float, default=0.5,
                        help='FTX coefficient')
    parser.add_argument('--learning-rate', type=float, default=5e-5,
                        help='Learning rate')
    parser.add_argument('--num-epochs', type=float, default=3.0,
                        help='Number of epochs')

    return parser.parse_args()


def str_to_bool(s):
    return s.lower() in ('true', '1', 'yes', 'on')


if __name__ == "__main__":
    args = parse_args()

    hoprank_config = {
        "use_difficulty_weight": str_to_bool(args.use_difficulty_weight),
        "use_position_weight": str_to_bool(args.use_position_weight),
        "pref_beta": args.pref_beta,
        "pref_ftx": args.pref_ftx,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_epochs,
    }

    trainer = HopRankTrainer(
        datasets=args.datasets,
        auto_sft_model=args.auto_sft_model,
        hoprank_config=hoprank_config
    )

    trainer.run()
