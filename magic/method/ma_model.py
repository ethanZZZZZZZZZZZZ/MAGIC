"""Missing-aware, persistent K/V expert pools for paired HSI/LiDAR observations."""
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from magic.models.constants import STATES
from magic.models.model import RanPACTokenMoEModel, attention_with_kv
from magic.models.token_moe import TokenMoEColumns


class PersistentColumns(TokenMoEColumns):
    """Create the three per-layer pools once and reuse them across all tasks."""

    def expand(self, active, reference):
        if set(active) != set(STATES):
            raise ValueError("Declare all three expert pools independently of data availability")
        if not self.rows:
            super().expand(active, reference)


class MissingAwareMoEModel(RanPACTokenMoEModel):
    """Apply one KV pool per observed view, with a common ViT backbone.

    The fused route is retained for checkpoints from the first MA experiment.
    In both routes the effective inputs include all scales before each expert B.
    """

    def __init__(self, backbone, *, view_routing="exclusive", expert_profile="historical_relu",
                 qr_init=False, base_full=False, **kwargs):
        if not isinstance(qr_init, bool) or base_full:
            raise ValueError("Use a boolean QR option and the frozen ViT block policy")
        self.qr_init = qr_init
        if view_routing not in ("exclusive", "fused"):
            raise ValueError("Unknown view routing")
        self.view_routing = view_routing
        if expert_profile not in ("historical_relu", "fixed_linear"):
            raise ValueError("Unknown KV expert profile")
        if expert_profile == "historical_relu" and view_routing != "exclusive":
            raise ValueError("Historical KV experts require exclusive view routing")
        self.expert_profile = expert_profile
        super().__init__(backbone, base_full=False, **kwargs)
        if self.routing != "specific" or (self.qr_init and self.rank > self.dim):
            raise ValueError("Require three observation pools and feasible QR dimensions")
        self.columns = nn.ModuleList([
            PersistentColumns(self.dim, self.rank, self.gate, self.temperature,
                              self.routing, self.expert_count, self.top_k)
            for _ in self.backbone.blocks
        ])

    def expand_stage(self, new_global_class_ids, state_support=STATES):
        states = ({name for name, enabled in state_support.items() if enabled}
                  if isinstance(state_support, Mapping) else set(state_support))
        if states != set(STATES):
            raise ValueError("Always declare the full, HSI-only and LiDAR-only model states")
        initialize_qr = self.qr_init and not self.heads
        super().expand_stage(new_global_class_ids, states)
        if initialize_qr:
            with torch.no_grad():
                for column in self.columns:
                    for pool in column.rows[0].values():
                        for expert in pool.experts:
                            weight = expert.down.weight
                            q, r = torch.linalg.qr(weight.detach().cpu().double().T, mode="reduced")
                            weight.copy_((q * r.diagonal().sign()).T)

    def apply_freeze_policy(self, stage_id=None):
        if stage_id is not None and stage_id != len(self.heads) - 1:
            raise ValueError("Freeze policy applies to the current task")
        self.requires_grad_(False)
        for parameter in self.parameters():
            parameter.grad = None
        if self.heads and not self._teacher:
            learn_interface = len(self.heads) == 1 and not self.interface_frozen
            if learn_interface:
                self.backbone.patch_embed.requires_grad_(True)
                self.backbone.pos_embed.requires_grad_(True)
                self.backbone.cls_token.requires_grad_(not self.freeze_cls)
            for column in self.columns:
                for pool in column.rows[0].values():
                    pool.signature.requires_grad_(learn_interface)
                    for expert in pool.experts:
                        expert.signature.requires_grad_(learn_interface)
                        expert.down.weight.requires_grad_(learn_interface and self.expert_profile == "historical_relu")
                        expert.up.weight.requires_grad_(True)
            self.heads[-1].requires_grad_(True)
        self.train(self.training)

    def freeze_interface(self):
        super().freeze_interface()
        self.apply_freeze_policy()

    def expert_weights(self):
        for level, column in enumerate(self.columns):
            if column.rows:
                for state, pool in column.rows[0].items():
                    for index, expert in enumerate(pool.experts):
                        yield level, state, index, expert.up.weight

    def _expert_delta(self, pool, tokens):
        # p is the actual sparse full-softmax top-k weight (including E/k).
        ids, selected = pool.route(tokens)
        p = selected.new_zeros((*tokens.shape[:2], self.expert_count)).scatter(-1, ids, selected)
        cosine = F.cosine_similarity(tokens.float(), pool.signature.float(), dim=-1, eps=1e-6)
        gate = 2 * torch.sigmoid(cosine / self.temperature) if self.gate == "independent_sigmoid" else cosine
        down = torch.cat([expert.down.weight for expert in pool.experts])
        z = F.linear(tokens, down).unflatten(-1, (self.expert_count, self.rank))
        scale = self.rho * p * gate.unsqueeze(-1)
        u = z * scale.to(z.dtype).unsqueeze(-1)
        up = torch.cat([expert.up.weight for expert in pool.experts], dim=1)
        return F.linear(u.flatten(-2), up), u

    @staticmethod
    def _advance(block, stream, pre_norm, delta):
        attended, _ = attention_with_kv(block.attn, pre_norm, delta, rho=1.)
        stream = stream + block.drop_path(attended)
        hidden = block.mlp_drop(block.act(block.fc1(block.norm2(stream))))
        return stream + block.drop_path(block.mlp_drop(block.fc2(hidden)))

    def forward_from_tokens(self, tokens, *, features_only=False, collect_inputs=False,
                            response_accumulator=None):
        if not self.heads:
            raise RuntimeError("Expand the base task before forwarding")
        if response_accumulator is not None:
            raise ValueError("Use paired margin collection for missing-aware historical statistics")
        if self.expert_profile == "historical_relu":
            inputs = {} if collect_inputs else None
            result = super().forward_from_tokens(tokens, features_only=features_only, expert_inputs=inputs)
            if collect_inputs:
                result["expert_inputs"] = inputs
            return result
        observed, state, _ = self._assemble(tokens)
        streams = {state: observed}
        fuse_modalities = state == "complete" and self.view_routing == "fused"
        if fuse_modalities:
            for modality, single in (("hsi", "hsi_only"), ("lidar", "lidar_only")):
                streams[single] = self._assemble({modality: tokens[modality]})[0]
        effective_inputs = {}
        for level, (block, column) in enumerate(zip(self.backbone.blocks, self.columns)):
            normalized = {name: block.norm1(x) for name, x in streams.items()}
            delta = {}
            for name, x in normalized.items():
                delta[name], u = self._expert_delta(column.rows[0][name], x)
                if collect_inputs:
                    effective_inputs[level, name] = u.detach()
            if fuse_modalities:
                delta["complete"] = delta["complete"] + delta["hsi_only"] + delta["lidar_only"]
            # The last block only needs to advance the stream supplying the logits.
            next_states = (state,) if level == len(self.columns) - 1 else streams.keys()
            streams = {name: self._advance(block, streams[name], normalized[name], delta[name])
                       for name in next_states}
        features = self.backbone.norm(streams[state])[:, 0]
        result = {"features": features}
        if not features_only:
            result["logits"] = torch.cat([head(features) for head in self.heads], dim=1)
        if collect_inputs:
            result["expert_inputs"] = effective_inputs
        return result

    def get_extra_state(self):
        meta = super().get_extra_state()
        meta.update(adapter_placement="missing_aware_three_stream_kv_v1",
                    adapter_down=self.expert_profile, qr_init=self.qr_init,
                    full_fusion=("complete_pool_only" if self.view_routing == "exclusive"
                                 else "aligned_joint_plus_hsi_plus_lidar_kv_residuals"))
        return meta
