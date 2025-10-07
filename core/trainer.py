import warnings
from collections import defaultdict
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal, Optional, Union

import torch
import torch.nn.functional as F
from transformers import Trainer
from typing_extensions import override

from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ..dpo.trainer import CustomDPOTrainer
from ..trainer_utils import get_batch_logps, nested_detach


if TYPE_CHECKING:
    from transformers import PreTrainedModel
    from ...hparams import FinetuningArguments


logger = get_logger(__name__)


class HopRankTrainer(CustomDPOTrainer):
    r"""
    HopRank Trainer with two-dimensional adaptive weighting:
    - W_hard: Difficulty weighting based on hop differences
    - Delta_position: Position weighting based on current ranking
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.use_difficulty_weight = getattr(self.finetuning_args, 'use_difficulty_weight', True)
        self.use_position_weight = getattr(self.finetuning_args, 'use_position_weight', True)

        self.difficulty_power = getattr(self.finetuning_args, 'difficulty_power', 1.0)
        self.min_difficulty_weight = getattr(self.finetuning_args, 'min_difficulty_weight', 0.1)
        self.position_power = getattr(self.finetuning_args, 'position_power', 1.0)

        self.log_weights = getattr(self.finetuning_args, 'log_weights', False)

        logger.info(f"HopRank Trainer initialized:")
        logger.info(f"  - use_difficulty_weight: {self.use_difficulty_weight}")
        logger.info(f"  - use_position_weight: {self.use_position_weight}")
        logger.info(f"  - difficulty_power: {self.difficulty_power}")
        logger.info(f"  - loss_type: {self.loss_type}")
        logger.info(f"  - beta: {self.beta}")
        logger.info(f"  - ftx_gamma: {self.ftx_gamma}")

    def _is_listwise_batch(self, batch: dict[str, torch.Tensor]) -> bool:
        return any(key in batch for key in ['n_rejected', 'rejected_count', 'listwise_metadata'])

    @override
    def get_batch_loss_metrics(
        self,
        model: "PreTrainedModel",
        batch: dict[str, torch.Tensor],
        train_eval: Literal["train", "eval"] = "train",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

        if self._is_listwise_batch(batch):
            return self._compute_listwise_loss_metrics(model, batch, train_eval)
        else:
            return super().get_batch_loss_metrics(model, batch, train_eval)

    def _compute_listwise_loss_metrics(
        self,
        model: "PreTrainedModel",
        batch: dict[str, torch.Tensor],
        train_eval: Literal["train", "eval"] = "train",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

        metrics = {}

        if self.finetuning_args.use_ref_model:
            batch = nested_detach(batch, clone=True)

        all_logits = model(**batch, return_dict=True, use_cache=False).logits.to(torch.float32)

        option_logps, option_logits, metadata = self._parse_listwise_outputs(all_logits, batch)

        ref_option_logps = None
        if True:
            ref_option_logps = self._compute_reference_listwise_logps(model, batch)

        if self.loss_type == "hoprank":
            loss, loss_metrics = self._compute_hoprank_loss(option_logps, ref_option_logps, metadata, train_eval)
        elif self.loss_type in ["dpo", "sigmoid", "ipo"]:
            loss, loss_metrics = self._compute_listwise_dpo_loss(option_logps, ref_option_logps, metadata, train_eval)
        else:
            raise ValueError(f"Unsupported loss type for HopRank: {self.loss_type}")

        metrics.update(loss_metrics)

        return loss, metrics

    def _parse_listwise_outputs(
        self,
        all_logits: torch.Tensor,
        batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:

        batch_size = batch.get('batch_size', 1)
        n_rejected = batch.get('n_rejected', 3)
        total_options = 1 + n_rejected

        all_logps, valid_length = get_batch_logps(
            logits=all_logits,
            labels=batch["labels"],
            ld_alpha=self.ld_alpha if hasattr(self, 'ld_alpha') else None
        )

        all_logps_sum = all_logps
        all_logps_avg = all_logps / valid_length

        if self.loss_type in ["ipo", "orpo", "simpo"]:
            all_logps = all_logps / valid_length

        option_logps = all_logps.view(batch_size, total_options)
        option_logps_avg = all_logps_avg.view(batch_size, total_options)
        option_logits = all_logits.view(batch_size, total_options, -1)
        valid_length_reshaped = valid_length.view(batch_size, total_options)

        metadata = {
            'chosen_meta': batch.get('chosen_meta', []),
            'rejected_meta_list': batch.get('rejected_meta_list', []),
            'n_rejected': n_rejected,
            'batch_size': batch_size,
            'option_logps_avg': option_logps_avg,
            'valid_length': valid_length_reshaped
        }

        return option_logps, option_logits, metadata

    def _compute_reference_listwise_logps(
        self,
        model: "PreTrainedModel",
        batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:

        if not self.finetuning_args.use_ref_model:
            return None

        if self.ref_model is None:
            ref_model = model
            ref_context = self.accelerator.unwrap_model(model).disable_adapter()
        else:
            ref_model = self.ref_model
            ref_context = nullcontext()

        with torch.no_grad(), ref_context:
            ref_logits = ref_model(**batch, return_dict=True, use_cache=False).logits.to(torch.float32)
            ref_option_logps, _, _ = self._parse_listwise_outputs(ref_logits, batch)

        return ref_option_logps

    def _compute_hoprank_loss(
        self,
        option_logps: torch.Tensor,
        ref_option_logps: Optional[torch.Tensor],
        metadata: dict,
        train_eval: str
    ) -> tuple[torch.Tensor, dict]:

        batch_size = metadata['batch_size']
        n_rejected = metadata['n_rejected']
        total_loss = 0.0
        total_sft_loss = 0.0
        total_pairs = 0

        difficulty_weights = []
        position_weights = []

        chosen_rewards = []
        rejected_rewards = []

        for batch_idx in range(batch_size):
            chosen_logp = option_logps[batch_idx, 0]
            rejected_logps = option_logps[batch_idx, 1:]

            chosen_logp_avg = metadata['option_logps_avg'][batch_idx, 0]

            chosen_meta = metadata['chosen_meta'][batch_idx] if metadata['chosen_meta'] else {}
            rejected_meta_list = metadata['rejected_meta_list'][batch_idx] if metadata['rejected_meta_list'] else [{}] * n_rejected

            sft_loss = -chosen_logp_avg
            total_sft_loss += sft_loss

            current_scores = option_logps[batch_idx]
            current_ranking = torch.argsort(current_scores, descending=True)

            for rej_idx, (rejected_logp, rejected_meta) in enumerate(zip(rejected_logps, rejected_meta_list)):

                if ref_option_logps is not None:
                    ref_chosen_logp = ref_option_logps[batch_idx, 0]
                    ref_rejected_logp = ref_option_logps[batch_idx, rej_idx + 1]
                    logits = self.beta * ((chosen_logp - rejected_logp) - (ref_chosen_logp - ref_rejected_logp))
                else:
                    logits = self.beta * (chosen_logp - rejected_logp)

                base_loss = -F.logsigmoid(logits)

                W_hard = self._compute_difficulty_weight(chosen_meta, rejected_meta)
                Delta_position = self._compute_position_weight(current_ranking, 0, rej_idx + 1)

                total_weight = W_hard * Delta_position
                weighted_loss = total_weight * base_loss

                total_loss += weighted_loss
                total_pairs += 1

                if self.log_weights:
                    difficulty_weights.append(W_hard.item())
                    position_weights.append(Delta_position.item())

                chosen_reward = self.beta * chosen_logp.detach()
                rejected_reward = self.beta * rejected_logp.detach()
                chosen_rewards.append(chosen_reward)
                rejected_rewards.append(rejected_reward)

        pure_hoprank_loss = total_loss / total_pairs if total_pairs > 0 else torch.tensor(0.0, device=option_logps.device)

        sft_loss = total_sft_loss / batch_size

        final_loss = pure_hoprank_loss
        if self.ftx_gamma > 1e-6:
            final_loss = pure_hoprank_loss + self.ftx_gamma * sft_loss

        prefix = "eval_" if train_eval == "eval" else ""
        metrics = {
            f"{prefix}hoprank_loss": pure_hoprank_loss.item(),
            f"{prefix}hoprank_sft_loss": sft_loss.item(),
            f"{prefix}hoprank_total_loss": final_loss.item(),
            f"{prefix}hoprank_pairs": total_pairs,
        }

        if chosen_rewards and rejected_rewards:
            chosen_rewards_tensor = torch.stack(chosen_rewards)
            rejected_rewards_tensor = torch.stack(rejected_rewards)

            metrics.update({
                f"{prefix}rewards/chosen": chosen_rewards_tensor.mean().item(),
                f"{prefix}rewards/rejected": rejected_rewards_tensor.mean().item(),
                f"{prefix}rewards/accuracies": (chosen_rewards_tensor > rejected_rewards_tensor).float().mean().item(),
                f"{prefix}rewards/margins": (chosen_rewards_tensor - rejected_rewards_tensor).mean().item(),
                f"{prefix}logps/chosen": option_logps[:, 0].mean().item(),
                f"{prefix}logps/rejected": option_logps[:, 1:].mean().item(),
            })

        if self.log_weights and difficulty_weights:
            metrics.update({
                f"{prefix}difficulty_weight_mean": sum(difficulty_weights) / len(difficulty_weights),
                f"{prefix}position_weight_mean": sum(position_weights) / len(position_weights),
            })

        return final_loss, metrics

    def _compute_listwise_dpo_loss(
        self,
        option_logps: torch.Tensor,
        ref_option_logps: Optional[torch.Tensor],
        metadata: dict,
        train_eval: str
    ) -> tuple[torch.Tensor, dict]:

        batch_size = metadata['batch_size']
        n_rejected = metadata['n_rejected']
        total_dpo_loss = 0.0
        total_sft_loss = 0.0
        total_pairs = 0

        for batch_idx in range(batch_size):
            chosen_logp = option_logps[batch_idx, 0]
            rejected_logps = option_logps[batch_idx, 1:]

            chosen_meta = metadata['chosen_meta'][batch_idx] if metadata['chosen_meta'] else {}
            rejected_meta_list = metadata['rejected_meta_list'][batch_idx] if metadata['rejected_meta_list'] else [{}] * n_rejected

            sft_loss = -chosen_logp
            total_sft_loss += sft_loss

            current_ranking = torch.argsort(option_logps[batch_idx], descending=True)

            for rej_idx, (rejected_logp, rejected_meta) in enumerate(zip(rejected_logps, rejected_meta_list)):

                if ref_option_logps is not None:
                    ref_chosen_logp = ref_option_logps[batch_idx, 0]
                    ref_rejected_logp = ref_option_logps[batch_idx, rej_idx + 1]
                    logits = self.beta * ((chosen_logp - rejected_logp) - (ref_chosen_logp - ref_rejected_logp))
                else:
                    logits = self.beta * (chosen_logp - rejected_logp)

                dpo_loss = -F.logsigmoid(logits)

                W_hard = self._compute_difficulty_weight(chosen_meta, rejected_meta)
                Delta_position = self._compute_position_weight(current_ranking, 0, rej_idx + 1)

                total_weight = W_hard * Delta_position
                weighted_dpo_loss = total_weight * dpo_loss

                total_dpo_loss += weighted_dpo_loss
                total_pairs += 1

        final_dpo_loss = total_dpo_loss / total_pairs if total_pairs > 0 else torch.tensor(0.0, device=option_logps.device)
        final_loss = final_dpo_loss

        if self.ftx_gamma > 1e-6:
            sft_component = self.ftx_gamma * (total_sft_loss / batch_size)
            final_loss += sft_component

        prefix = "eval_" if train_eval == "eval" else ""
        metrics = {
            f"{prefix}hoprank_dpo_loss": final_dpo_loss.item(),
            f"{prefix}hoprank_sft_loss": (total_sft_loss / batch_size).item(),
            f"{prefix}hoprank_total_pairs": total_pairs,
        }

        return final_loss, metrics

    def _compute_difficulty_weight(self, chosen_meta: dict, rejected_meta: dict) -> torch.Tensor:
        if not self.use_difficulty_weight:
            return torch.tensor(1.0)

        chosen_hop = chosen_meta.get('hop', 1)
        rejected_hop = rejected_meta.get('hop', 2)
        hop_diff = abs(chosen_hop - rejected_hop)

        if hop_diff == 0:
            return torch.tensor(1.0)

        weight = 1.0 / (hop_diff ** self.difficulty_power)
        weight = max(weight, self.min_difficulty_weight)

        return torch.tensor(weight)

    def _compute_position_weight(
        self,
        current_ranking: torch.Tensor,
        chosen_idx: int,
        rejected_idx: int
    ) -> torch.Tensor:
        if not self.use_position_weight:
            return torch.tensor(1.0)

        chosen_rank = (current_ranking == chosen_idx).nonzero(as_tuple=True)[0][0].float() + 1
        rejected_rank = (current_ranking == rejected_idx).nonzero(as_tuple=True)[0][0].float() + 1

        position_weight = torch.abs(1.0/chosen_rank - 1.0/rejected_rank)
        position_weight = position_weight ** self.position_power

        return position_weight

    @override
    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        if 'hoprank_total_loss' in logs and self.ftx_gamma > 1e-6:
            logs['loss'] = logs['hoprank_total_loss']

        return super().log(logs, *args, **kwargs)
