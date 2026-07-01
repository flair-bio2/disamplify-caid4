"""
Head and trunk architectures for per-residue prediction.

All arch classes accept (B, L, D_in) and return (B, L, out_dim).
They serve double duty:
  - As a trunk:  out_dim = cfg.trunk.hidden_dim  (shared representation)
  - As a head:   out_dim = 1                      (per-task scalar logit)

Factories
---------
make_trunk(cfg, in_dim) → nn.Module  (Identity when cfg.trunk.arch == "none")
make_head(cfg, in_dim)  → nn.Module  (out_dim=1, arch from cfg.head)
"""

from __future__ import annotations

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Arch classes — all output (B, L, out_dim)
# ---------------------------------------------------------------------------

class MLPHead(nn.Module):
    """Per-residue MLP, no cross-position mixing."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x)  # (B, L, out_dim)


class CNN1DHead(nn.Module):
    """3-layer 1D-CNN, kernel_size=5, captures ±2 residue context."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, out_dim, kernel_size, padding=pad),
        )

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x.transpose(1, 2)    # (B, D, L)
        x = self.net(x)           # (B, out_dim, L)
        return x.transpose(1, 2)  # (B, L, out_dim)


class DilatedCNNHead(nn.Module):
    """4-layer dilated 1D-CNN, dilations [1,2,4,8], receptive field = 25 residues."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        dilations = [1, 2, 4, 8]
        layers: list[nn.Module] = [nn.Conv1d(in_dim, hidden_dim, 1), nn.GELU()]
        for d in dilations:
            pad = d * (kernel_size // 2)
            layers += [
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size, dilation=d, padding=pad),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
        layers.append(nn.Conv1d(hidden_dim, out_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.net(x)
        return x.transpose(1, 2)


class _UNetBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + x  # residual


class UNetHead(nn.Module):
    """3-level U-Net over the sequence dimension."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv1d(in_dim, hidden_dim, 1)

        self.enc1 = _UNetBlock(hidden_dim, dropout=dropout)
        self.pool1 = nn.MaxPool1d(2, ceil_mode=True)

        self.enc2 = _UNetBlock(hidden_dim, dropout=dropout)
        self.pool2 = nn.MaxPool1d(2, ceil_mode=True)

        self.bottleneck = _UNetBlock(hidden_dim, dropout=dropout)

        self.up2 = nn.ConvTranspose1d(hidden_dim, hidden_dim, 2, stride=2)
        self.dec2_proj = nn.Conv1d(hidden_dim * 2, hidden_dim, 1)
        self.dec2 = _UNetBlock(hidden_dim, dropout=dropout)

        self.up1 = nn.ConvTranspose1d(hidden_dim, hidden_dim, 2, stride=2)
        self.dec1_proj = nn.Conv1d(hidden_dim * 2, hidden_dim, 1)
        self.dec1 = _UNetBlock(hidden_dim, dropout=dropout)

        self.head = nn.Conv1d(hidden_dim, out_dim, 1)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x.transpose(1, 2)   # (B, D, L)
        x = self.proj(x)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = _match_len(d2, e2)
        d2 = self.dec2(self.dec2_proj(torch.cat([d2, e2], dim=1)))

        d1 = self.up1(d2)
        d1 = _match_len(d1, e1)
        d1 = self.dec1(self.dec1_proj(torch.cat([d1, e1], dim=1)))

        return self.head(d1).transpose(1, 2)  # (B, L, out_dim)


def _match_len(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] > ref.shape[-1]:
        return x[..., : ref.shape[-1]]
    if x.shape[-1] < ref.shape[-1]:
        return F.pad(x, (0, ref.shape[-1] - x.shape[-1]))
    return x


class TransformerHead(nn.Module):
    """
    Transformer encoder: RoPE + SwiGLU + pre-RMSNorm.

    Each layer:
      x = x + Attention(RMSNorm(x))   # RoPE applied to Q and K
      x = x + FFN(RMSNorm(x))         # SwiGLU: silu(W_gate(x)) * W_up(x) → W_down
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [_TransformerLayer(hidden_dim, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = _RMSNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        # attention_mask: 1 = valid, 0 = padding  →  True = ignore (key_padding_mask convention)
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        x = self.proj(x)
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return self.out_proj(self.norm(x))  # (B, L, out_dim)


# ---------------------------------------------------------------------------
# Building blocks: RMSNorm, RoPE, SwiGLU, TransformerLayer
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, base: int = 10000) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for RoPE. Returns (cos, sin) each (seq_len, head_dim)."""
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, theta)          # (L, head_dim/2)
    freqs = torch.cat([freqs, freqs], dim=-1)  # (L, head_dim)
    return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, n_heads, L, head_dim)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


def _swiglu_ffn_dim(hidden_dim: int) -> int:
    """SwiGLU intermediate dimension: 8/3 × hidden, rounded to nearest multiple of 64."""
    raw = int(hidden_dim * 8 / 3)
    return (raw + 63) // 64 * 64


class _SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        ffn_dim = _swiglu_ffn_dim(dim)
        self.w_gate = nn.Linear(dim, ffn_dim, bias=False)
        self.w_up   = nn.Linear(dim, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class _TransformerLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(dim)
        self.norm2 = _RMSNorm(dim)
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.ffn = _SwiGLUFFN(dim, dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self._attn(self.norm1(x), key_padding_mask)
        x = x + self.ffn(self.norm2(x))
        return x

    def _attn(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        B, L, D = x.shape
        H, Hd = self.n_heads, self.head_dim

        def _split(t):
            return t.view(B, L, H, Hd).transpose(1, 2)  # (B, H, L, Hd)

        q, k, v = _split(self.q_proj(x)), _split(self.k_proj(x)), _split(self.v_proj(x))

        cos, sin = _build_rope_cache(L, Hd, x.device)
        cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, L, Hd)
        sin = sin.unsqueeze(0).unsqueeze(0)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

        # Build additive attention bias from key_padding_mask
        attn_bias: torch.Tensor | None = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, L), True = ignore → set to -inf
            attn_bias = torch.zeros(B, 1, 1, L, device=x.device, dtype=x.dtype)
            attn_bias = attn_bias.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=self.attn_drop.p if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# Aux heads (unchanged; branch off trunk output z)
# ---------------------------------------------------------------------------

class ContinuousAuxHead(nn.Module):
    """Regression head for chezod_z, plddt, rsa. Returns (B, L, 1)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BinaryAuxHead(nn.Module):
    """Binary aux head. Returns (B, L, 1) logits."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MulticlassAuxHead(nn.Module):
    """Multi-class aux head for ELM motif classes. Returns (B, L, n_classes) logits."""

    def __init__(self, in_dim: int, n_classes: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProteinLevelAuxHead(nn.Module):
    """Protein-level binary head (LLPS driver). Mean-pools, returns (B, 1)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = x.mean(dim=1)
        return self.net(pooled)  # (B, 1)


# ---------------------------------------------------------------------------
# Registry and factories
# ---------------------------------------------------------------------------

ARCH_REGISTRY: dict[str, type[nn.Module]] = {
    "mlp": MLPHead,
    "cnn1d": CNN1DHead,
    "dilated_cnn": DilatedCNNHead,
    "unet": UNetHead,
    "transformer": TransformerHead,
}

AUX_HEAD_REGISTRY: dict[str, tuple[str, type[nn.Module]]] = {
    "chezod_z":       ("continuous",     ContinuousAuxHead),
    "plddt":          ("continuous",     ContinuousAuxHead),
    "rsa":            ("continuous",     ContinuousAuxHead),
    "llps_driver":    ("protein_level",  ProteinLevelAuxHead),
    "elm_motif_class":("multiclass",     MulticlassAuxHead),
}


def _build_arch(arch: str, in_dim: int, out_dim: int, kwargs: dict) -> nn.Module:
    cls = ARCH_REGISTRY[arch]
    valid = inspect.signature(cls.__init__).parameters
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return cls(in_dim=in_dim, out_dim=out_dim, **filtered)


def make_trunk(cfg, in_dim: int) -> nn.Module:
    """Build the shared trunk from cfg.trunk. Returns nn.Identity when arch=='none'."""
    arch = cfg.trunk.arch
    if arch == "none":
        return nn.Identity()
    kwargs = dict(cfg.trunk.get("kwargs", {}))
    out_dim = cfg.trunk.hidden_dim
    return _build_arch(arch, in_dim, out_dim, kwargs)


def trunk_out_dim(cfg, in_dim: int) -> int:
    """Return the output dimension of the trunk without building it."""
    if cfg.trunk.arch == "none":
        return in_dim
    return cfg.trunk.hidden_dim


def make_head(cfg, in_dim: int) -> nn.Module:
    """Build a single-task output head (out_dim=1) from cfg.head."""
    arch = cfg.head.arch
    kwargs = dict(cfg.head.get("kwargs", {}))
    return _build_arch(arch, in_dim, out_dim=1, kwargs=kwargs)


def make_aux_heads(
    cfg,
    in_dim: int,
    active_aux_tasks: list[str],
    elm_n_classes: int = 354,
) -> nn.ModuleDict:
    heads: dict[str, nn.Module] = {}
    for task in active_aux_tasks:
        if task not in AUX_HEAD_REGISTRY:
            raise ValueError(f"No aux head registered for task '{task}'")
        kind, cls = AUX_HEAD_REGISTRY[task]
        if kind == "multiclass":
            heads[task] = cls(in_dim=in_dim, n_classes=elm_n_classes)
        else:
            heads[task] = cls(in_dim=in_dim)
    return nn.ModuleDict(heads)
