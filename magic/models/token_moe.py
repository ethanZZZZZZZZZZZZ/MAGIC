# Adapted from the existing MIC/DIA experiment sources for repository-local use.
# The corresponding MIT notices are retained in THIRD_PARTY_NOTICES.md.
"""Sparse token-level experts for the existing MIC attention K/V interface.

All dependencies are imported from this repository package.
Each stage/state retains its original stage signature and owns a separate expert
pool. B therefore continues to compare the complete weighted K/V response.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .kv_base import MICModel, KVStageAdapter, StateAdapters, STATES


class StagePool(nn.Module):
    """One stage signature and a sparsely dispatched collection of K/V experts."""

    def __init__(self, dim, rank, expert_count, top_k, temperature):
        super().__init__()
        self.dim = dim
        self.expert_count = expert_count
        self.top_k = top_k
        self.temperature = temperature
        self.experts = nn.ModuleList([KVStageAdapter(dim, rank) for _ in range(expert_count)])
        # For E=1 this consumes the same random initialization as one old adapter.
        self.signature = nn.Parameter(self.experts[0].signature.detach().clone())

    def route(self, tokens):
        signatures = torch.stack([expert.signature for expert in self.experts])
        normalized_tokens = F.normalize(tokens.float(), dim=-1, eps=1e-6)
        normalized_signatures = F.normalize(signatures.float(), dim=-1, eps=1e-6)
        scores = F.linear(normalized_tokens, normalized_signatures) / self.temperature
        probabilities = scores.softmax(dim=-1)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        # Retaining the full-softmax probabilities permits a gradient at top-1.
        # This constant keeps the sum of uniform-routing weights equal to one.
        return indices, weights * (self.expert_count / self.top_k)

    def forward(self, tokens, *, routed_inputs=None):
        if tokens.ndim != 3 or tokens.shape[-1] != self.dim:
            raise ValueError("Expected K/V expert input [batch, tokens, hidden_dim]")
        indices, weights = self.route(tokens)
        flat = tokens.flatten(0, 1)
        indices = indices.flatten(0, 1)
        weights = weights.flatten(0, 1)
        result = flat.new_zeros((len(flat), 2 * self.dim))
        for expert_id, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == expert_id)
            if rows.numel() == 0:
                continue
            selected_tokens = flat.index_select(0, rows)
            hidden = F.relu(expert.down(selected_tokens))
            if routed_inputs is not None:
                with torch.no_grad():
                    routed_inputs.flatten(0, 1)[rows, expert_id] = (
                        hidden * weights[rows, slots, None].to(hidden.dtype)).to(routed_inputs.dtype)
            response = expert.up(hidden)
            weighted = response * weights[rows, slots, None].to(response.dtype)
            result = result.index_add(0, rows, weighted.to(result.dtype))
        return result.reshape(*tokens.shape[:-1], 2 * self.dim)


class TokenMoEColumns(StateAdapters):
    """Preserve stage/state selection and trace shapes, with token MoE inside each row."""

    def __init__(self, dim, rank, gate, temperature, routing, expert_count=4, top_k=2):
        super().__init__(dim, rank, gate, temperature, routing)
        if (isinstance(expert_count, bool) or not isinstance(expert_count, int) or
                isinstance(top_k, bool) or not isinstance(top_k, int) or
                not 1 <= top_k <= expert_count):
            raise ValueError("Require integer expert_count >= top_k >= 1")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Routing temperature must be finite and positive")
        self.expert_count = expert_count
        self.top_k = top_k

    def expand(self, active, reference):
        branches = {
            state: StagePool(self.dim, self.rank, self.expert_count, self.top_k,
                             self.temperature).to(reference)
            for state in STATES if state in active
        }
        if self.routing == "shared" and branches:
            branches = {"shared": next(iter(branches.values()))}
        self.rows.append(nn.ModuleDict(branches))

    def forward(self, tokens, state, trace_stage_ids=(), *, routed_inputs=None):
        active = self.active_branches(state)
        if routed_inputs is not None and len(active) != 1:
            raise ValueError("Per-expert history requires a single active pool per view")
        if not active:
            return None, None
        denom = tokens.norm(p=2, dim=-1, keepdim=True, dtype=torch.float32).clamp_min(1e-6)
        signatures = torch.stack([pool.signature for _, pool in active])
        cosine = F.linear(tokens, F.normalize(signatures, dim=-1, eps=1e-6)).float() / denom
        if self.gate == "independent_sigmoid":
            gates = 2.0 * torch.sigmoid(cosine / self.temperature)
        elif len(self.rows) == 1:
            gates = cosine
        else:
            gates = cosine.softmax(-1)
        delta = tokens.new_zeros((*tokens.shape[:-1], 2 * self.dim))
        selected = []
        for index, (stage, pool) in enumerate(active):
            response = pool(tokens) if routed_inputs is None else pool(tokens, routed_inputs=routed_inputs)
            if routed_inputs is not None:
                routed_inputs.mul_(gates[..., index, None, None].detach())
            response = response * gates[..., index, None].to(response.dtype)
            delta = delta + response
            if stage in trace_stage_ids:
                selected.append((stage, response))
        if not selected:
            return delta, None
        stages, terms = zip(*selected)
        return delta, (stages, torch.stack(terms, dim=2))

    @torch.no_grad()
    def routing_stats(self, tokens, state):
        """Return per-stage expert assignment counts for these tokens, on their device."""
        return {stage: torch.bincount(pool.route(tokens)[0].reshape(-1), minlength=self.expert_count)
                for stage, pool in self.active_branches(state)}


class TokenMoEModel(MICModel):
    """MIC model with full-network base training and frozen historical expert pools.

The inherited image forward, token replay, total-response B traces and classifier
outputs have the same public interface. A full-base checkpoint includes the
finetuned backbone. Call freeze_interface() after base training before token caching.
"""

    def __init__(self, backbone, expert_count=4, top_k=2, base_full=True, **kwargs):
        if (isinstance(expert_count, bool) or not isinstance(expert_count, int) or
                isinstance(top_k, bool) or not isinstance(top_k, int) or
                not 1 <= top_k <= expert_count):
            raise ValueError("Require integer expert_count >= top_k >= 1")
        if not isinstance(base_full, bool):
            raise ValueError("base_full must be boolean")
        self.expert_count, self.top_k, self.base_full = expert_count, top_k, base_full
        if base_full:
            kwargs["stem_trainable"] = True
        super().__init__(backbone, **kwargs)
        self.columns = nn.ModuleList([
            TokenMoEColumns(self.dim, self.rank, self.gate, self.temperature,
                            self.routing, expert_count, top_k)
            for _ in self.backbone.blocks
        ])
        self.apply_freeze_policy()

    def apply_freeze_policy(self, stage_id=None):
        super().apply_freeze_policy(stage_id)
        if (self.base_full and len(self.heads) == 1 and not self._teacher
                and not self.interface_frozen):
            self.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if (self.base_full and len(self.heads) == 1 and not self._teacher
                and not self.interface_frozen):
            self.backbone.train(mode)
            self.second_stem.train(mode)
        return self

    def get_extra_state(self):
        extra = super().get_extra_state()
        extra.update(format=4, adapter_placement="attention_kv_token_moe",
                     expert_count=self.expert_count, top_k=self.top_k, base_full=self.base_full,
                     checkpoint_storage="full_model", expert_weighting="full_softmax_topk_times_E_over_k")
        return extra

    def compact_state_dict(self):
        """Keep the legacy method name while retaining every fine-tuned base tensor."""
        return {name: (value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value))
                for name, value in self.state_dict().items()}

    def load_compact_state_dict(self, state):
        meta = state.get("_extra_state")
        if not isinstance(meta, dict):
            raise ValueError("Missing token-MoE checkpoint metadata")
        expected = self.get_extra_state()
        dynamic = {"classes", "support", "interface_frozen"}
        if any(meta.get(name) != value for name, value in expected.items() if name not in dynamic):
            raise ValueError("Checkpoint MoE topology/settings differ from this model")
        classes, support = meta.get("classes"), meta.get("support")
        if not isinstance(classes, (list, tuple)) or not isinstance(support, (list, tuple)):
            raise ValueError("Missing checkpoint class and observation-state history")
        if not classes or len(classes) != len(support):
            raise ValueError("Incomplete checkpoint stage history")
        # Validate before altering the live topology or copying any weight tensors.
        labels_seen = set()
        for labels, states in zip(classes, support):
            if (not labels or len(labels) != len(set(labels)) or labels_seen.intersection(labels)
                    or not states or not set(states) <= set(STATES)):
                raise ValueError("Invalid class or observation-state history")
            labels_seen.update(labels)
        if self.heads:
            if classes != self.stage_class_ids or support != self.stage_state_support:
                raise ValueError("Checkpoint stage history differs from this model")
            target = self
        else:
            # Strictly validate a disposable copy so failure cannot partly expand
            # or overwrite the receiving model.
            target = copy.deepcopy(self)
            for labels, states in zip(classes, support):
                target.expand_stage(labels, states)
        reference = target.state_dict()
        if set(state) != set(reference):
            raise ValueError("Incomplete or incompatible full-model checkpoint")
        for name, tensor in reference.items():
            if torch.is_tensor(tensor):
                saved = state[name]
                if not torch.is_tensor(saved) or saved.shape != tensor.shape:
                    raise ValueError("Checkpoint tensor shape mismatch: " + name)
        if target is not self:
            for labels, states in zip(classes, support):
                self.expand_stage(labels, states)
        self.interface_frozen = bool(meta["interface_frozen"])
        self.load_state_dict(state, strict=True)
        self.apply_freeze_policy()
        return self
