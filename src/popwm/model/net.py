"""Red generadora: ViT sobre parches de 8×8 píxeles (tipo JiT) que predice el cuadro siguiente LIMPIO.

Entrada por parche, apilada por canales: el cuadro ruidoso + los L cuadros de contexto (3·(1+L) canales)
y, opcionalmente (kid_channel), la máscara de la caja del príncipe en el cuadro a generar (+1 canal): la pose
en el estado del mundo solo entra por adaLN (global) y no dice a cada parche dónde dibujarlo.
40×25 = 1000 tokens, los mismos que midieron E0.2 (latencia en la laptop) y el bloque 1 (costo en la A100).
Condición por adaLN-zero (DiT): τ (nivel de ruido), las K teclas previas y la cubeta de ruido del contexto
(aumento de ruido de GameNGen). Las compuertas y la capa de salida empiezan en cero: al iniciar, la red
devuelve 0 y cada bloque es la identidad, lo que estabiliza el comienzo del entrenamiento.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NetConfig:
    dim: int = 384
    depth: int = 12
    heads: int = 6
    patch: int = 8
    ctx: int = 4
    hist: int = 8
    n_actions: int = 18
    buckets: int = 10
    height: int = 200
    width: int = 320
    state_classes: tuple = ()  # clases de cada variable del estado del mundo (popwm.model.state); () = sin estado
    residual: bool = False  # salida = último cuadro del contexto + cambio: al iniciar equivale a «copia»
    kid_channel: bool = False  # canal extra de entrada: máscara de la caja del príncipe en el cuadro a generar
    room_var: int = -1  # índice de «sala» en el estado: la sala del cuadro A GENERAR entra como condición; −1 = no


CONFIGS = {
    "tiny": NetConfig(dim=64, depth=2, heads=4),
    "s": NetConfig(),
    "m": NetConfig(dim=512, depth=12, heads=8),
    "l": NetConfig(dim=768, depth=12, heads=12),
}


def timestep_embedding(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Embedding sinusoidal de τ ∈ [0, 1] (escalado ×1000, como en DiT)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * 1000 * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _zero(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))
        self.ada = nn.Sequential(nn.SiLU(), _zero(nn.Linear(dim, 6 * dim)))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c)[:, None].chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1) + sh1
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + g1 * self.proj(a)
        return x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + sh2)


class WorldNet(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        p, d = cfg.patch, cfg.dim
        self.grid = (cfg.height // p, cfg.width // p)
        self.embed = nn.Conv2d(3 * (1 + cfg.ctx) + int(cfg.kid_channel), d, kernel_size=p, stride=p)
        self.pos = nn.Parameter(torch.randn(1, self.grid[0] * self.grid[1], d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.act_emb = nn.Embedding(cfg.n_actions, 64)
        self.act_proj = nn.Linear(cfg.hist * 64, d)
        self.bucket_emb = nn.Embedding(cfg.buckets, d)
        self.blocks = nn.ModuleList(Block(d, cfg.heads) for _ in range(cfg.depth))
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), _zero(nn.Linear(d, 2 * d)))
        self.out = _zero(nn.Linear(d, p * p * 3))
        if cfg.state_classes:
            # Condición: un embedding por (variable, clase) + una fila «desconocido» por variable, todos en cero:
            # un modelo de la fase 1 cargado aquí devuelve exactamente lo mismo al empezar el ajuste.
            classes = torch.tensor(cfg.state_classes)
            self.register_buffer("state_classes", classes, persistent=False)
            self.register_buffer("state_offsets", torch.cumsum(classes + 1, 0) - (classes + 1), persistent=False)
            self.state_emb = nn.Embedding(int((classes + 1).sum()), d)
            nn.init.zeros_(self.state_emb.weight)
            # Cabeza: una consulta de atención por variable sobre los tokens finales (mira la reja, la baldosa…).
            V, cmax = len(cfg.state_classes), max(cfg.state_classes)
            self.state_query = nn.Parameter(torch.randn(V, d) * 0.02)
            self.state_out = nn.Linear(d, cmax)
            self.register_buffer("state_mask", torch.arange(cmax)[None] >= classes[:, None], persistent=False)
        if cfg.room_var >= 0:
            # Sala del cuadro a generar (25 + «desconocida»), en cero al iniciar: en un cruce, la condición del
            # paso t es la sala VIEJA; esto le dice qué sala dibujar (la decide la tabla de vecinos, ver flow.sample).
            self.room_next_emb = nn.Embedding(26, d)
            nn.init.zeros_(self.room_next_emb.weight)

    def forward(self, noisy: torch.Tensor, ctx: torch.Tensor, actions: torch.Tensor, tau: torch.Tensor,
                bucket: torch.Tensor, state: torch.Tensor | None = None, kid_mask: torch.Tensor | None = None,
                room_next: torch.Tensor | None = None):
        """noisy [B,3,H,W], ctx [B,L,3,H,W], actions [B,K] (0..17), tau [B], bucket [B] → cuadro limpio [B,3,H,W].

        Con estado del mundo (cfg.state_classes): `state` [B,V] (−1 = desconocido) entra como condición y la
        salida es (cuadro, logits [B,V,Cmax]) del estado del paso siguiente.
        Con cfg.kid_channel: `kid_mask` [B,1,H,W] (0/1, caja del príncipe en el cuadro a generar; None = ceros)
        entra como canal extra: cada parche sabe si el príncipe va ahí. Se ignora sin kid_channel.
        Con cfg.room_var ≥ 0: `room_next` [B] (sala del cuadro a generar; −1 o None = desconocida).
        """
        B = noisy.shape[0]
        parts = [noisy, ctx.flatten(1, 2)]
        if self.cfg.kid_channel:
            parts.append(torch.zeros_like(noisy[:, :1]) if kid_mask is None else kid_mask.to(noisy))
        x = torch.cat(parts, dim=1)
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        c = (self.t_mlp(timestep_embedding(tau)) + self.act_proj(self.act_emb(actions).flatten(1))
             + self.bucket_emb(bucket))
        has_state = bool(self.cfg.state_classes)
        if has_state:
            if state is None:
                state = torch.full((B, len(self.cfg.state_classes)), -1, dtype=torch.long, device=noisy.device)
            idx = self.state_offsets + torch.where(state < 0, self.state_classes, state)
            c = c + self.state_emb(idx).sum(1)
        if self.cfg.room_var >= 0:
            rn = torch.full((B,), -1, dtype=torch.long, device=noisy.device) if room_next is None else room_next
            c = c + self.room_next_emb(torch.where((rn < 0) | (rn > 24), 25, rn))
        for blk in self.blocks:
            t = blk(t, c)
        h = self.final_norm(t)
        shift, scale = self.final_ada(c)[:, None].chunk(2, dim=-1)
        out = self.out(h * (1 + scale) + shift)
        gh, gw, p = *self.grid, self.cfg.patch
        frame = out.view(B, gh, gw, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(B, 3, gh * p, gw * p)
        if self.cfg.residual:
            frame = frame + ctx[:, -1]
        if not has_state:
            return frame
        att = torch.softmax(self.state_query @ h.transpose(1, 2) / h.shape[-1] ** 0.5, dim=-1)  # [B,V,N]
        logits = self.state_out(att @ h + self.state_query).float()
        return frame, logits.masked_fill(self.state_mask, -1e4)
