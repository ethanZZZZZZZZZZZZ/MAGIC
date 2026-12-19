# Adapted from the existing MIC/DIA experiment sources for repository-local use.
# The corresponding MIT notices are retained in THIRD_PARTY_NOTICES.md.
"""Token-routed DIA bottlenecks correcting ViT attention keys and values.

All tensors entering encode_modality are three-channel Houston contour maps.
Separate token sequences share the pretrained spatial grid. The caller groups
views by their actual (or legally derived) sensor state before entering the ViT.
"""
from collections.abc import Mapping
import copy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .adapter import StageAdapter
from .constants import STATES as STATE_NAMES


MODALITIES = ("hsi", "lidar")
STATES = STATE_NAMES
_MODS_TO_STATE = {frozenset(MODALITIES): "complete", frozenset(["hsi"]): "hsi_only",
                  frozenset(["lidar"]): "lidar_only"}


class KVStageAdapter(StageAdapter):
    """One signature and rank-r encoding, with distinct output rows for K and V."""

    def __init__(self, dim, rank):
        super().__init__(dim, rank)
        # The inherited up-projection is all zeros. Extend it without drawing
        # random numbers so the down matrices and signatures retain DIA's seeds.
        self.up.out_features = 2 * dim
        self.up.weight = nn.Parameter(self.up.weight.new_zeros((2 * dim, rank)))


class StateAdapters(nn.Module):
    """One K/V adapter per supported (stage, state) at one attention block."""

    def __init__(self, dim, rank, gate, temperature, routing):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.gate = gate
        self.temperature = temperature
        self.routing = routing
        self.rows = nn.ModuleList()

    def expand(self, active, reference):
        branches = {
            state: KVStageAdapter(self.dim, self.rank).to(reference)
            for state in STATES if state in active
        }
        # Draw the same initial tensors in both arms. Only the first branch
        # survives in the shared arm, so following blocks have paired seeds.
        if self.routing == "shared" and branches:
            branches = {"shared": next(iter(branches.values()))}
        self.rows.append(nn.ModuleDict(branches))

    def active_branches(self, state):
        key = "shared" if self.routing == "shared" else state
        return [(i, row[key]) for i, row in enumerate(self.rows) if key in row]

    def forward(self, tokens, state, trace_stage_ids):
        active = self.active_branches(state)
        if not active:
            return None, None
        denom = tokens.norm(p=2, dim=-1, keepdim=True, dtype=torch.float32).clamp_min(1e-6)
        signatures = torch.stack([branch.signature for _, branch in active])
        cosine = F.linear(tokens, F.normalize(signatures, dim=-1, eps=1e-6)).float() / denom
        if self.gate == "independent_sigmoid":
            gates = 2.0 * torch.sigmoid(cosine / self.temperature)
        elif len(self.rows) == 1:
            gates = cosine
        else:
            gates = cosine.softmax(-1)
        # Preserve DIA's efficient batched bottlenecks. The up-projection is
        # linear, so applying scalar token gates at rank r gives the same result.
        down = torch.cat([branch.down.weight for _, branch in active], dim=0)
        hidden = F.relu(F.linear(tokens, down)).unflatten(-1, (len(active), self.rank))
        weighted = hidden * gates.to(hidden.dtype).unsqueeze(-1)
        up = torch.cat([branch.up.weight for _, branch in active], dim=1)
        delta = F.linear(weighted.flatten(-2), up)
        selected = [(i, F.linear(weighted[..., j, :], branch.up.weight))
                    for j, (i, branch) in enumerate(active) if i in trace_stage_ids]
        if not selected:
            return delta, None
        stages, terms = zip(*selected)
        return delta, (stages, torch.stack(terms, dim=2))


def attention_with_kv(attn, tokens, delta, rho, diagnostics):
    """Apply the token-dependent correction immediately after the packed projection."""
    b, n, _ = tokens.shape
    gate = attn.gate(tokens).sigmoid() if getattr(attn, "gate", None) is not None else None
    qkv = attn.qkv(tokens)
    dim = qkv.shape[-1] // 3
    q, kv = qkv.split((dim, 2 * dim), dim=-1)
    stats = None
    if diagnostics:
        with torch.no_grad():
            kv_norm = kv.float().norm(dim=-1).mean()
            update_norm = rho * delta.float().norm(dim=-1).mean() if delta is not None else kv_norm.new_zeros(())
            stats = {"kv_norm": kv_norm, "adapter_norm": update_norm, "ratio": update_norm / kv_norm.clamp_min(1e-8)}
    if delta is not None:
        qkv = torch.cat((q, kv + rho * delta), dim=-1)
    # Reuse the frozen timm attention's normalization, scaling, dropout,
    # optional output gate and output projection, with its usual QKV layout.
    q, k, v = qkv.reshape(b, n, 3, attn.num_heads, dim // attn.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    if attn.fused_attn:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn.attn_drop.p if attn.training else 0.0)
    else:
        weights = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        out = attn.attn_drop(weights) @ v
    out = out.transpose(1, 2).reshape(b, n, dim)
    if getattr(attn, "norm", None) is not None:
        out = attn.norm(out)
    if gate is not None:
        out = out * gate
    return attn.proj_drop(attn.proj(out)), stats


class MICModel(nn.Module):
    """One shared classifier and stage-specific K/V corrections for all seen classes."""

    def __init__(self, backbone, rank=8, gate="independent_sigmoid", temperature=None,
                 rho=0.1, trace_layers=(3, 7, 11), stem_trainable=False,
                 zero_init_heads=False, routing="specific"):
        super().__init__()
        if rank < 1 or rho <= 0:
            raise ValueError("rank and rho must be positive")
        if gate not in ("independent_sigmoid", "dia_original"):
            raise ValueError("Unknown gate: " + str(gate))
        if temperature is None:
            temperature = 0.2 if gate == "independent_sigmoid" else 1.0
        if temperature <= 0 or (gate == "dia_original" and temperature != 1.0):
            raise ValueError("dia_original requires temperature=1.0; sigmoid needs T>0")
        if not set(trace_layers).issubset(range(len(backbone.blocks))):
            raise ValueError("trace layer index exceeds the backbone")
        if backbone.pos_embed.shape[1] != backbone.patch_embed.num_patches + 1:
            raise ValueError("Expected pretrained ViT with one CLS and one position per patch")
        self.backbone = backbone.requires_grad_(False)
        self.dim = backbone.embed_dim
        self.rank = rank
        self.gate = gate
        self.temperature = temperature
        self.rho = rho
        if routing not in ("shared", "specific"):
            raise ValueError(f"Unknown adapter routing {routing}")
        self.routing = routing
        self.trace_layers = tuple(sorted(set(trace_layers)))
        self.stem_trainable = stem_trainable
        self.zero_init_heads = zero_init_heads
        self.interface_frozen = not stem_trainable
        self.num_tokens = backbone.patch_embed.num_patches
        # Two independently addressable pretrained patch encoders; both start
        # with the same RGB weights, operating on separate three-axis contours.
        self.second_stem = copy.deepcopy(backbone.patch_embed)
        self.modality_embedding = nn.Parameter(torch.empty(2, 1, self.dim))
        nn.init.normal_(self.modality_embedding, std=0.02, generator=torch.Generator().manual_seed(0))
        self.columns = nn.ModuleList([
            StateAdapters(self.dim, rank, gate, temperature, routing) for _ in backbone.blocks
        ])
        self.heads = nn.ModuleList()
        self.stage_class_ids = []
        self.stage_state_support = []
        self._teacher = False
        self.apply_freeze_policy()

    @classmethod
    def from_checkpoint(cls, path, **kwargs):
        import timm

        path = Path(path).expanduser()
        if not path.is_file() or path.suffix.lower() != ".npz":
            raise ValueError("Provide the existing Google/Flax ViT-B/16 Houston .npz checkpoint")
        backbone = timm.create_model("vit_base_patch16_224", pretrained=False,
                                     img_size=48, in_chans=3, num_classes=0)
        backbone.load_pretrained(str(path))
        return cls(backbone, **kwargs)

    @property
    def global_class_to_logit_index(self):
        labels = (label for row in self.stage_class_ids for label in row)
        return {label: i for i, label in enumerate(labels)}

    def _make_head(self, classes):
        return nn.Linear(self.dim, classes)

    def expand_stage(self, new_global_class_ids, state_support):
        if self._teacher:
            raise RuntimeError("Cannot expand a teacher")
        support = ({s for s, enabled in state_support.items() if enabled}
                   if isinstance(state_support, Mapping) else set(state_support))
        if not support <= set(STATES):
            raise ValueError("Unknown observation state: " + str(support - set(STATES)))
        labels = tuple(map(int, new_global_class_ids))
        if (not labels or len(labels) != len(set(labels))
                or set(labels).intersection(self.global_class_to_logit_index)):
            raise ValueError("Each stage needs unique, previously unseen labels")
        if self.heads:
            self.freeze_interface()
        self.stage_class_ids.append(labels)
        self.stage_state_support.append(tuple(s for s in STATES if s in support))
        reference = self.backbone.cls_token
        for column in self.columns:
            column.expand(support, reference)
        head = self._make_head(len(labels)).to(reference)
        if self.zero_init_heads:
            nn.init.zeros_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        self.heads.append(head)
        self.apply_freeze_policy()

    def freeze_interface(self):
        self.interface_frozen = True
        for module in (self.backbone.patch_embed, self.second_stem):
            module.requires_grad_(False).eval()
        self.modality_embedding.requires_grad_(False)

    def apply_freeze_policy(self, stage_id=None):
        if stage_id is not None and stage_id != len(self.heads) - 1:
            raise ValueError("Freeze policy is defined for the current stage")
        self.requires_grad_(False)
        for parameter in self.parameters():
            parameter.grad = None
        if self.heads and not self._teacher:
            if not self.interface_frozen:
                self.backbone.patch_embed.requires_grad_(True)
                self.second_stem.requires_grad_(True)
                self.modality_embedding.requires_grad_(True)
            for column in self.columns:
                column.rows[-1].requires_grad_(True)
            self.heads[-1].requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(False if self._teacher else mode)
        self.backbone.eval()
        self.second_stem.eval()
        for column in self.columns:
            column.eval()
            if column.rows and not self._teacher:
                column.rows[-1].train(mode)
        for head in self.heads[:-1]:
            head.eval()
        return self

    def snapshot_teacher(self):
        if not self.heads:
            raise RuntimeError("Base stage has no historical teacher")
        teacher = copy.deepcopy(self)
        teacher._teacher = True
        teacher.freeze_interface()
        teacher.apply_freeze_policy()
        return teacher.eval()

    def encode_modality(self, name, x):
        if name not in MODALITIES or x.ndim != 4 or tuple(x.shape[1:]) != (3, 11, 11):
            raise ValueError("Expected one visible sensor's [B,3,11,11] contour map")
        stem = self.backbone.patch_embed if name == "hsi" else self.second_stem
        resized = F.interpolate(x, size=stem.img_size, mode="bilinear", align_corners=False)
        return stem(resized)

    def encode_available_modalities(self, contour_by_modality):
        if frozenset(contour_by_modality) not in _MODS_TO_STATE:
            raise ValueError("Expected at least one known visible sensor")
        return {m: self.encode_modality(m, contour_by_modality[m])
                for m in MODALITIES if m in contour_by_modality}

    def _assemble(self, tokens):
        state = _MODS_TO_STATE.get(frozenset(tokens))
        if state is None:
            raise ValueError("A view must supply its visible modalities only")
        vit = self.backbone
        batch = next(iter(tokens.values())).shape[0]
        parts = [(vit.cls_token + vit.pos_embed[:, :1]).expand(batch, -1, -1)]
        ids = [-1]
        for ordinal, name in enumerate(MODALITIES):
            if name not in tokens:
                continue
            z = tokens[name]
            if z.shape != (batch, self.num_tokens, self.dim):
                raise ValueError("Per-modality tokens have incompatible shape")
            parts.append(z + vit.pos_embed[:, 1:] + self.modality_embedding[ordinal])
            ids.extend(range(ordinal * self.num_tokens, (ordinal + 1) * self.num_tokens))
        x = vit.norm_pre(vit.pos_drop(torch.cat(parts, dim=1)))
        return x, state, ids

    def forward_from_tokens(self, tokens, trace_stage_ids=(), record_ids=None, diagnostics=False,
                            trace_total=False):
        if not self.heads:
            raise RuntimeError("Expand the base stage before forwarding")
        traces_for = frozenset(trace_stage_ids)
        if not traces_for.issubset(range(len(self.heads))):
            raise ValueError("Requested trace for a stage absent from this model")
        x, state, ids = self._assemble(tokens)
        record_ids = None if record_ids is None else tuple(record_ids)
        if record_ids is not None and len(record_ids) != x.shape[0]:
            raise ValueError("Expected one record ID per row in this view batch")
        token_ids = torch.tensor(ids, device=x.device) if traces_for or trace_total else None
        trace, stats = {}, {}
        for level, (block, column) in enumerate(zip(self.backbone.blocks, self.columns)):
            p = block.norm1(x)
            delta, history = column(p, state, traces_for if level in self.trace_layers else ())
            attn_out, layer_stats = attention_with_kv(block.attn, p, delta, self.rho, diagnostics)
            x = x + block.drop_path1(block.ls1(attn_out))
            x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
            if diagnostics:
                stats[level] = layer_stats
            if history is not None or (trace_total and level in self.trace_layers):
                item = {"state_id": state, "token_ids": token_ids, "record_ids": record_ids}
                trace[level] = item
            if history is not None:
                stages, terms = history
                item.update(responses=terms, old_stage_ids=stages)
            if trace_total and level in self.trace_layers:
                if delta is None:
                    raise ValueError("Replay view lacks an active K/V adapter")
                # Concatenated K and V corrections before the fixed rho scale.
                item["total_response"] = delta
                item["active_stage_ids"] = tuple(i for i, _ in column.active_branches(state))
        features = self.backbone.norm(x[:, 0])
        logits = torch.cat([head(features) for head in self.heads], dim=1)
        return {"logits": logits, "features": features, "trace": trace, "stats": stats}

    def forward(self, contour_by_modality, **kwargs):
        return self.forward_from_tokens(self.encode_available_modalities(contour_by_modality), **kwargs)

    def interface_hash(self):
        """Identity of stem and token assembly, apart from external preprocessing."""
        digest = hashlib.sha256(b"MIC-contour-v1;bilinear48-align_corners_false;cls,hsi,lidar")
        for tensor in (self.backbone.cls_token, self.backbone.pos_embed, self.modality_embedding,
                       *self.backbone.patch_embed.state_dict().values(),
                       *self.second_stem.state_dict().values()):
            digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
        return digest.hexdigest()

    def get_extra_state(self):
        return {"format": 3, "adapter_placement": "attention_kv_shared_down", "routing": self.routing,
                "classes": self.stage_class_ids, "support": self.stage_state_support,
                "rank": self.rank, "gate": self.gate, "temperature": self.temperature,
                "rho": self.rho, "trace_layers": self.trace_layers,
                "stem_trainable": self.stem_trainable, "zero_init_heads": self.zero_init_heads,
                "interface_frozen": self.interface_frozen}

    def set_extra_state(self, state):
        expected = self.get_extra_state()
        if any(state.get(k) != v for k, v in expected.items() if k != "interface_frozen"):
            raise ValueError("Checkpoint topology/settings differ from the receiving model")
        if state["interface_frozen"]:
            self.freeze_interface()

    def compact_state_dict(self):
        """Store deltas and interface while referencing the immutable pretrained ViT separately."""
        return {name: (value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value))
                for name, value in self.state_dict().items()
                if not name.startswith("backbone.") or name.startswith("backbone.patch_embed.")}

    def load_compact_state_dict(self, state):
        meta = state["_extra_state"]
        if not self.heads:
            for labels, support in zip(meta["classes"], meta["support"]):
                self.expand_stage(labels, support)
        if set(state) != set(self.compact_state_dict()):
            raise ValueError("Incomplete or incompatible compact checkpoint")
        self.load_state_dict(state, strict=False)
        self.apply_freeze_policy()
        return self
