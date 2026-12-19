"""Repository-local four/eight-block ViT and original token K/V MoE integration.

The historical class name is retained for exact checkpoint compatibility.
The matched core is initialized locally; no adjacent experiment repository is
imported. FFN adapters/prompts are omitted from the actual K/V architecture.
"""
import copy
import hashlib
import math
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .token_moe import TokenMoEColumns, TokenMoEModel
from . import vit


MODALITIES = ("hsi", "lidar")
MODALITY_CHANNELS = {"hsi": slice(0, 144), "lidar": slice(144, 145)}
STATES_BY_MODALITIES = {
    frozenset(MODALITIES): "complete",
    frozenset(("hsi",)): "hsi_only",
    frozenset(("lidar",)): "lidar_only",
}


def classifier_options(config):
    """Opt-in cosine head; absent configuration preserves legacy linear models."""
    if config is None:
        return {"type": "linear"}
    if not isinstance(config, Mapping):
        raise ValueError("Classifier must be a linear or cosine configuration")
    if config.get("type") == "linear" and set(config) == {"type"}:
        return {"type": "linear"}
    if config.get("type") not in ("cosine", "cosine_prototype") or set(config) - {"type", "scale"}:
        raise ValueError("Use linear, cosine, or cosine_prototype with a fixed positive scale")
    scale = config.get("scale", 30.0)
    if (isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError("Cosine scale must be finite and positive")
    return {"type": config["type"], "scale": float(scale)}


class CosineHead(nn.Linear):
    """Learn class directions by CE, with one fixed old/new scale and no bias."""

    def __init__(self, dim, classes, scale):
        # Consume exactly the legacy Linear initialization draws, including its
        # discarded bias, so changing the head does not alter RNG progression.
        super().__init__(dim, classes, bias=True)
        self.register_parameter("bias", None)
        self.scale = scale

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            values = F.normalize(features.float(), dim=-1, eps=1e-6)
            directions = F.normalize(self.weight.float(), dim=-1, eps=1e-6)
            return self.scale * F.linear(values, directions)


def build_bare_backbone(in_chans=65, depth=4):
    """Construct the local CLS ViT without FFN adapters or prompt tokens."""
    if isinstance(depth, bool) or not isinstance(depth, int) or depth not in (4, 8):
        raise ValueError("Matched random ViT depth must be 4 or 8")
    tuning = SimpleNamespace(ffn_adapt=False, ffn_option="parallel", ffn_num=64,
                             d_model=192, vpt_on=False, vpt_num=0)
    backbone = vit.VisionTransformer(
        img_size=11, patch_size=1, in_chans=in_chans, embed_dim=192, depth=depth,
        num_heads=4, mlp_ratio=4, qkv_bias=True, num_classes=0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), global_pool=False,
        drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
        tuning_config=tuning,
    )
    source = Path(vit.__file__).resolve()
    return backbone, source, hashlib.sha256(source.read_bytes()).hexdigest()


def attention_with_kv(attn, tokens, delta, rho, diagnostics=False):
    """Keep the source attention arithmetic, adding only weighted K/V deltas."""
    batch, count, dim = tokens.shape
    query, key, value = attn.q_proj(tokens), attn.k_proj(tokens), attn.v_proj(tokens)
    stats = None
    if diagnostics:
        with torch.no_grad():
            kv_norm = torch.cat((key, value), dim=-1).float().norm(dim=-1).mean()
            update_norm = (rho * delta.float().norm(dim=-1).mean()
                           if delta is not None else kv_norm.new_zeros(()))
            stats = {"kv_norm": kv_norm, "adapter_norm": update_norm,
                     "ratio": update_norm / kv_norm.clamp_min(1e-8)}
    if delta is not None:
        dk, dv = delta.split(dim, dim=-1)
        key, value = key + rho * dk, value + rho * dv
    query = attn._shape(query, count, batch).view(batch * attn.num_heads, -1, attn.head_dim)
    key = attn._shape(key, -1, batch).view(batch * attn.num_heads, -1, attn.head_dim)
    value = attn._shape(value, -1, batch).view(batch * attn.num_heads, -1, attn.head_dim)
    weights = F.softmax(torch.bmm(query, key.transpose(1, 2)) * attn.scale, dim=-1)
    output = torch.bmm(attn.attn_drop(weights), value)
    output = output.view(batch, attn.num_heads, count, attn.head_dim)
    output = output.transpose(1, 2).reshape(batch, count, dim)
    return attn.proj_drop(attn.proj(output)), stats


class RanPACTokenMoEModel(TokenMoEModel):
    """Same original routing/B/C API; one fused HSI plus LiDAR spatial stream."""

    def __init__(self, backbone, expert_count=4, top_k=2, base_full=True,
                 rank=8, gate="independent_sigmoid", temperature=0.2, rho=0.1,
                 trace_layers=(0, 2, 3), stem_trainable=True,
                 zero_init_heads=False, routing="specific", in_chans=145,
                 hsi_channels=144, freeze_cls=False, input_subspace=None,
                 classifier=None):
        # Avoid the original constructor's second full stem/modality embedding:
        # these would change the shared single-stream ViT architecture.
        nn.Module.__init__(self)
        self.classifier = classifier_options(classifier)
        if self.classifier["type"] != "linear" and zero_init_heads:
            raise ValueError("Cosine class directions require nonzero initialization")
        if not isinstance(base_full, bool) or rank < 1 or rho <= 0:
            raise ValueError("Invalid base training policy, rank, or K/V scale")
        if (isinstance(in_chans, bool) or not isinstance(in_chans, int)
                or isinstance(hsi_channels, bool) or not isinstance(hsi_channels, int)
                or hsi_channels < 1 or in_chans != hsi_channels + 1
                or not isinstance(freeze_cls, bool)):
            raise ValueError("Require positive HSI channels plus one LiDAR channel and a boolean CLS policy")
        if gate not in ("independent_sigmoid", "dia_original"):
            raise ValueError("Unknown stage gate")
        if temperature <= 0 or (gate == "dia_original" and temperature != 1.0):
            raise ValueError("Invalid routing temperature")
        if routing not in ("specific", "shared"):
            raise ValueError("Unknown state routing")
        depth = len(backbone.blocks)
        if (backbone.embed_dim != 192 or depth not in (4, 8)
                or backbone.patch_embed.num_patches != 121
                or backbone.patch_embed.proj.in_channels != in_chans
                or tuple(backbone.patch_embed.proj.kernel_size) != (1, 1)
                or tuple(backbone.patch_embed.proj.stride) != (1, 1)
                or tuple(backbone.pos_embed.shape) != (1, 122, 192)):
            raise ValueError(f"Expected the matched 4/8-layer, 192D, {in_chans}-channel ViT")
        if (backbone.tuning_config.ffn_adapt or backbone.tuning_config.vpt_on
                or backbone.global_pool or backbone.dist_token is not None):
            raise ValueError("Use the bare CLS ViT without RanPAC FFN adapters or prompts")
        if any(block.attn.num_heads != 4 or block.fc1.out_features != 768
               for block in backbone.blocks):
            raise ValueError("Expected four attention heads and MLP ratio four")
        if not set(trace_layers).issubset(range(depth)):
            raise ValueError("A B constraint layer lies outside the backbone")
        self.backbone = backbone
        self.in_chans, self.hsi_channels, self.freeze_cls = in_chans, hsi_channels, freeze_cls
        self.modality_channels = {"hsi": slice(0, hsi_channels),
                                  "lidar": slice(hsi_channels, in_chans)}
        self.dim, self.num_tokens = 192, 121
        self.rank, self.gate, self.temperature, self.rho = rank, gate, temperature, rho
        self.trace_layers = tuple(sorted(set(trace_layers)))
        self.routing, self.zero_init_heads = routing, zero_init_heads
        self.expert_count, self.top_k, self.base_full = expert_count, top_k, base_full
        self.stem_trainable = bool(stem_trainable or base_full)
        self.interface_frozen = not self.stem_trainable
        # Preserve legacy parameter names while keeping only the current model.
        # Hard birth-time input projection is intentionally outside this package.
        if input_subspace is not None and (
                not isinstance(input_subspace, dict) or input_subspace.get("enabled", False)):
            raise ValueError("This repository supports joint response moments, not hard input-subspace projection")
        self.input_subspace_config = None
        self.columns = nn.ModuleList([
            TokenMoEColumns(self.dim, rank, gate, temperature, routing, expert_count, top_k)
            for _ in backbone.blocks
        ])
        self.heads = nn.ModuleList()
        self.stage_class_ids, self.stage_state_support = [], []
        self._teacher = False
        self.initialization_provenance = {}
        self.apply_freeze_policy()








    @classmethod
    def from_local_backbone(cls, seed=1993, ffn_num=64, vpt_num=100, depth=4, **kwargs):
        """Initialize the matched core using repository-local ViT code only.

        The temporary FFN adapters/prompts reproduce the established random
        initialization sequence and are discarded before the K/V model is
        constructed. No neighboring repository, JSON config, trained model or
        pretrained network weights are read. The returned baseline can train
        its input interface and experts before becoming a shared-response base.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Require a nonnegative integer initialization seed")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth not in (4, 8):
            raise ValueError("Matched random ViT depth must be 4 or 8")
        if (isinstance(ffn_num, bool) or not isinstance(ffn_num, int) or ffn_num < 1
                or isinstance(vpt_num, bool) or not isinstance(vpt_num, int) or vpt_num < 0):
            raise ValueError("Require positive FFN width and nonnegative prompt count for matched initialization")
        kwargs.setdefault("in_chans", 65)
        if (isinstance(kwargs["in_chans"], bool) or not isinstance(kwargs["in_chans"], int)
                or kwargs["in_chans"] < 2):
            raise ValueError("Require HSI channels plus one LiDAR input channel")
        kwargs.setdefault("hsi_channels", kwargs["in_chans"] - 1)
        if (isinstance(kwargs["hsi_channels"], bool) or not isinstance(kwargs["hsi_channels"], int)
                or kwargs["hsi_channels"] != kwargs["in_chans"] - 1):
            raise ValueError("Require in_chans = hsi_channels + 1")
        kwargs.setdefault("base_full", False)
        kwargs.setdefault("stem_trainable", True)
        kwargs.setdefault("freeze_cls", True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            reference = vit.vit_muffle_adapter(ffn_num=ffn_num, vpt_num=vpt_num,
                                               in_chans=kwargs["in_chans"], depth=depth)
            core, omitted = {}, []
            for name, value in reference.state_dict().items():
                if name.startswith("embeddings.") or ".adaptmlp." in name:
                    omitted.append(name)
                else:
                    core[name] = value.detach().cpu().clone()
            backbone, source, source_hash = build_bare_backbone(kwargs["in_chans"], depth=depth)
            backbone.load_state_dict(core, strict=True)
            model = cls(backbone, **kwargs)
            if any(not torch.equal(value, backbone.state_dict()[name]) for name, value in core.items()):
                raise RuntimeError("Shared tensors differ from the local matched initialization")
            digest = hashlib.sha256()
            for name in sorted(core):
                value = core[name]
                digest.update(name.encode())
                digest.update(str((tuple(value.shape), str(value.dtype))).encode())
                digest.update(value.contiguous().numpy().tobytes())
        model.initialization_provenance = {
            "initialization": "untrained repository-local matched random factory; shared tensors copied exactly",
            "pretrained": False, "trained_checkpoint_loaded": False, "seed": seed,
            "backbone_source": str(source), "backbone_source_sha256": source_hash,
            "factory": "vit_muffle_adapter", "factory_ffn_num": ffn_num,
            "factory_vpt_num": vpt_num, "factory_config": None,
            "core_tensor_count": len(core), "core_sha256": digest.hexdigest(),
            "omitted_ranpac_parameters": sorted(omitted),
            "configuration": {"depth": depth, "embed_dim": 192, "heads": 4, "mlp_ratio": 4,
                              "input_channels": model.in_chans, "hsi_channels": model.hsi_channels,
                              "img_size": 11, "patch_size": 1, "ffn_adapter": False, "vpt": False},
        }
        return model

    def _make_head(self, classes):
        if self.classifier["type"] == "cosine_prototype":
            from ..prototypes import MeanPrototypeHead
            return MeanPrototypeHead(self.dim, classes, self.classifier["scale"])
        if self.classifier["type"] == "cosine":
            return CosineHead(self.dim, classes, self.classifier["scale"])
        return super()._make_head(classes)

    def freeze_interface(self):
        self.interface_frozen = True
        self.backbone.patch_embed.requires_grad_(False).eval()
        self.backbone.cls_token.requires_grad_(False)
        self.backbone.pos_embed.requires_grad_(False)

    def apply_freeze_policy(self, stage_id=None):
        if stage_id is not None and stage_id != len(self.heads) - 1:
            raise ValueError("Freeze policy is defined for the current stage")
        self.requires_grad_(False)
        for parameter in self.parameters():
            parameter.grad = None
        if self.heads and not self._teacher:
            if self.base_full and len(self.heads) == 1 and not self.interface_frozen:
                self.requires_grad_(True)
            else:
                if not self.interface_frozen:
                    self.backbone.patch_embed.requires_grad_(True)
                    self.backbone.cls_token.requires_grad_(not self.freeze_cls)
                    self.backbone.pos_embed.requires_grad_(True)
                for column in self.columns:
                    column.rows[-1].requires_grad_(True)
                self.heads[-1].requires_grad_(True)
        if self.freeze_cls:
            self.backbone.cls_token.requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        nn.Module.train(self, False if self._teacher else mode)
        if not (self.base_full and len(self.heads) == 1 and not self._teacher
                and not self.interface_frozen):
            self.backbone.eval()
        for column in self.columns:
            column.eval()
            if column.rows and not self._teacher:
                column.rows[-1].train(mode)
        for head in self.heads[:-1]:
            head.eval()
        return self

    def encode_modality(self, name, inputs):
        channels = self.hsi_channels if name == "hsi" else 1
        if name not in MODALITIES or inputs.ndim != 4 or tuple(inputs.shape[1:]) != (channels, 11, 11):
            raise ValueError(f"Expected HSI [B,{self.hsi_channels},11,11] or LiDAR [B,1,11,11]")
        projection = self.backbone.patch_embed.proj
        # Cache contributions before their sum, bias, and optional patch norm.
        # Their sum is the original joint convolution algebraically.
        contribution = F.conv2d(inputs, projection.weight[:, self.modality_channels[name]],
                                None, projection.stride, projection.padding,
                                projection.dilation, projection.groups)
        return contribution.flatten(2).transpose(1, 2)

    def encode_available_modalities(self, modalities):
        if frozenset(modalities) not in STATES_BY_MODALITIES:
            raise ValueError("Expected at least one known visible sensor")
        return {name: self.encode_modality(name, modalities[name])
                for name in MODALITIES if name in modalities}

    def _assemble(self, tokens):
        state = STATES_BY_MODALITIES.get(frozenset(tokens))
        if state is None:
            raise ValueError("A view must supply its visible modalities only")
        batch = next(iter(tokens.values())).shape[0]
        if any(value.shape != (batch, self.num_tokens, self.dim) for value in tokens.values()):
            raise ValueError("Cached modality contributions must be [B,121,192]")
        available = [tokens[name] for name in MODALITIES if name in tokens]
        patches = available[0]
        if len(available) == 2:
            patches = patches + available[1]
        bias = self.backbone.patch_embed.proj.bias
        if bias is not None:
            patches = patches + bias
        patches = self.backbone.patch_embed.norm(patches)
        cls = self.backbone.cls_token.expand(batch, -1, -1)
        values = torch.cat((cls, patches), dim=1) + self.backbone.pos_embed
        return self.backbone.pos_drop(values), state, [-1, *range(self.num_tokens)]

    def forward_from_tokens(self, tokens, trace_stage_ids=(), record_ids=None,
                            diagnostics=False, trace_total=False, trace_only=False,
                            subspace_accumulator=None, features_only=False, expert_inputs=None):
        if trace_only and not trace_total:
            raise ValueError("trace_only requires trace_total=True")
        if not self.heads:
            raise RuntimeError("Expand the base stage before forwarding")
        if subspace_accumulator is not None:
            raise ValueError("Hard input-subspace statistics are not part of this repository")
        traces_for = frozenset(trace_stage_ids)
        if not traces_for.issubset(range(len(self.heads))):
            raise ValueError("Requested trace for a stage absent from this model")
        x, state, ids = self._assemble(tokens)
        record_ids = None if record_ids is None else tuple(record_ids)
        if record_ids is not None and len(record_ids) != len(x):
            raise ValueError("Expected one record ID per row in this view batch")
        token_ids = torch.tensor(ids, device=x.device) if traces_for or trace_total else None
        trace, stats = {}, {}
        for level, (block, column) in enumerate(zip(self.backbone.blocks, self.columns)):
            normalized = block.norm1(x)
            requested = traces_for if level in self.trace_layers else ()
            if expert_inputs is None:
                delta, history = column(normalized, state, requested)
            else:
                routed = normalized.new_zeros((*normalized.shape[:2], self.expert_count, self.rank))
                delta, history = column(normalized, state, requested, routed_inputs=routed)
                expert_inputs[level, state] = routed.mul_(self.rho)
            attended, layer_stats = attention_with_kv(block.attn, normalized, delta, self.rho, diagnostics)
            x = x + block.drop_path(attended)
            residual = x
            x = block.mlp_drop(block.act(block.fc1(block.norm2(x))))
            x = residual + block.drop_path(block.mlp_drop(block.fc2(x)))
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
                        raise ValueError("Replay view lacks an active K/V expert pool")
                    item["total_response"] = delta
                    item["active_stage_ids"] = tuple(i for i, _ in column.active_branches(state))
        if trace_only:
            return {"trace": trace, "stats": stats}
        features = self.backbone.norm(x)[:, 0]
        if features_only:
            return {"features": features, "trace": trace, "stats": stats}
        logits = torch.cat([head(features) for head in self.heads], dim=1)
        return {"logits": logits, "features": features, "trace": trace, "stats": stats}

    def interface_hash(self):
        if self.in_chans == 145 and self.hsi_channels == 144:
            description = b"Houston-shared145-conv1-fused-components-v1;11x11;CLS;noVPT;noFFNadapter"
        else:
            description = (f"HSI{self.hsi_channels}-LiDAR1-shared{self.in_chans}-conv1-fused-components-v1;"
                           "11x11;CLS;noVPT;noFFNadapter").encode()
        digest = hashlib.sha256(description)
        for tensor in (self.backbone.cls_token, self.backbone.pos_embed,
                       *self.backbone.patch_embed.state_dict().values()):
            digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
        return digest.hexdigest()

    def get_extra_state(self):
        extra = super().get_extra_state()
        depth = len(self.backbone.blocks)
        extra.update(format=5, backbone_configuration=(f"houston_vit_{depth}x192_h4_p1_mlp4_bare"
                     if self.in_chans == 145 else f"joint_vit_{depth}x192_h4_p1_mlp4_bare"),
                     token_interface=f"{self.in_chans}_channel_conv_bias_free_modality_contributions_v1",
                     num_spatial_tokens=121, ffn_adapter=False, vpt=False,
                     input_channels={"hsi": self.hsi_channels, "lidar": 1})
        # Preserve the exact legacy Houston metadata for old checkpoints.
        if self.freeze_cls or self.in_chans != 145:
            extra["freeze_cls"] = self.freeze_cls
        if self.classifier["type"] != "linear":
            extra["classifier"] = dict(self.classifier)
        if self.classifier["type"] == "cosine_prototype":
            extra["prototype_protocol"] = {
                "version": 1, "feature": "complete_final_layernorm_cls",
                "mean": "l2_normalize_samples_then_mean_then_l2",
                "updates": "current_train_before_first_epoch_and_after_every_epoch",
                "old_prototypes": "frozen_at_birth", "mean_gradient": "detached",
                "train_loss": "cross_entropy_over_all_seen_cosine_prototypes",
                "classifier_parameters": 0}
        return extra
