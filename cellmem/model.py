"""
CellMem model components.

Architecture
------------
- Backbone: DLinear (trend + seasonal decomposition)
- Memory: dual-branch global / node prototype memory
- Graph: prototype-conditioned low-rank dynamic adjacency
- Fusion: prototype-aware gated residual
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DLinear(nn.Module):
    """
    Lightweight temporal backbone with moving-average decomposition.

    @param seq_len: input length
    @param pred_len: prediction horizon
    @param individual: kept for API compatibility (shared heads are used)
    """

    def __init__(self, seq_len: int, pred_len: int, individual: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.individual = individual
        self.Linear_Trend = nn.Linear(seq_len, pred_len)
        self.Linear_Seasonal = nn.Linear(seq_len, pred_len)

    @staticmethod
    def moving_average(x: torch.Tensor, kernel_size: int = 25) -> torch.Tensor:
        """
        Apply 1D moving average along time.

        @param x: [B, L, N]
        @return: trend [B, L, N]
        """
        if kernel_size <= 1:
            return x
        pad = (kernel_size - 1) // 2
        weight = torch.ones(1, 1, kernel_size, device=x.device) / kernel_size
        b, l, n = x.shape
        x_ = x.permute(0, 2, 1).reshape(b * n, 1, l)
        trend = torch.conv1d(nn.functional.pad(x_, (pad, pad), mode="replicate"), weight)
        return trend.squeeze(1).reshape(b, n, l).permute(0, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        @param x: [B, L_in, N]
        @return: [B, L_out, N]
        """
        trend = self.moving_average(x)
        seasonal = x - trend
        out_trend = self.Linear_Trend(trend.transpose(1, 2)).transpose(1, 2)
        out_seasonal = self.Linear_Seasonal(seasonal.transpose(1, 2)).transpose(1, 2)
        return out_trend + out_seasonal


class ProtoDrivenGraph(nn.Module):
    """
    Prototype-conditioned dynamic graph.

    Maintains K low-rank prototype subgraphs and mixes them with global
    prototype weights ``w_g`` to form a sample-specific adjacency.
    """

    def __init__(
        self,
        n_nodes: int,
        K: int,
        self_loop_alpha: float = 0.2,
        topk: int = 10,
        rank: int = 8,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.K = K
        self.topk = topk
        self.self_loop_alpha = self_loop_alpha
        self.E1 = nn.Parameter(torch.randn(K, n_nodes, rank) * 0.02)
        self.E2 = nn.Parameter(torch.randn(K, n_nodes, rank) * 0.02)

    def forward(self, w_g: torch.Tensor) -> torch.Tensor:
        """
        @param w_g: [B, K] prototype attention weights
        @return: A [B, N, N] row-normalised adjacency
        """
        A_k = torch.bmm(self.E1, self.E2.transpose(1, 2))
        A_k = torch.softmax(A_k, dim=-1)
        I = torch.eye(self.n_nodes, device=w_g.device)
        A_k = A_k - torch.diag_embed(torch.diagonal(A_k, dim1=-2, dim2=-1))
        if self.topk < self.n_nodes:
            vals, idx = torch.topk(A_k, k=self.topk, dim=-1)
            mask = torch.zeros_like(A_k).scatter_(-1, idx, 1.0)
            A_k = A_k * mask
        B = w_g.size(0)
        A_flat = A_k.view(self.K, -1)
        A_mix = (w_g @ A_flat).view(B, self.n_nodes, self.n_nodes)
        A_mix = A_mix + self.self_loop_alpha * I.unsqueeze(0)
        row_sum = A_mix.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return A_mix / row_sum


class ProtoAwareGate(nn.Module):
    """
    Gate residual spatial correction using prototype features.
    """

    def __init__(self, n_nodes: int):
        super().__init__()
        self.gate_proj = nn.Linear(2 * n_nodes, n_nodes)

    def forward(self, proto_feat: torch.Tensor, graph_residual: torch.Tensor) -> torch.Tensor:
        """
        @param proto_feat: [B, N]
        @param graph_residual: [B, N]
        @return: gated residual [B, N]
        """
        gate = torch.sigmoid(self.gate_proj(torch.cat([proto_feat, graph_residual], dim=-1)))
        return gate * graph_residual


class GlobalNodeProtoMemory(nn.Module):
    """
    Dual-branch prototype memory (global temporal regimes + node heterogeneity).

    Returns an additive prototype feature and global attention weights used by
    ``ProtoDrivenGraph``.
    """

    def __init__(
        self,
        seq_len: int,
        n_nodes: int,
        d_query: int = 32,
        K_global: int = 16,
        K_node: int = 8,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.d_query = d_query
        self.temperature = max(temperature, 1e-6)

        self.global_enc = nn.Sequential(
            nn.Linear(2 * n_nodes, d_query),
            nn.GELU(),
            nn.Linear(d_query, d_query),
        )
        self.M_global = nn.Parameter(torch.randn(K_global, d_query) * 0.02)
        self.V_global = nn.Parameter(torch.randn(K_global, n_nodes) * 0.02)
        self.gate_g = nn.Linear(d_query, 1)

        self.node_enc = nn.Sequential(
            nn.Linear(seq_len, d_query),
            nn.GELU(),
            nn.Linear(d_query, d_query),
        )
        self.M_node = nn.Parameter(torch.randn(K_node, d_query) * 0.02)
        self.V_node = nn.Parameter(torch.randn(K_node, n_nodes) * 0.02)
        self.gate_n = nn.Linear(d_query, 1)

    def forward(self, x: torch.Tensor):
        """
        @param x: [B, T, N]
        @return: proto_feat [B, N], w_g [B, K_global]
        """
        B, T, N = x.shape
        x_mean = x.mean(dim=1)
        x_last = x[:, -1, :]
        g = self.global_enc(torch.cat([x_mean, x_last], dim=-1))
        logits_g = (g @ self.M_global.t()) / self.temperature
        w_g = torch.softmax(logits_g, dim=-1)
        feat_g = w_g @ self.V_global
        alpha = torch.sigmoid(self.gate_g(g))

        q = self.node_enc(x.transpose(1, 2))
        logits_n = (q @ self.M_node.t()) / self.temperature
        w_n = torch.softmax(logits_n, dim=-1)
        feat_n = (w_n @ self.V_node).diagonal(dim1=-2, dim2=-1)
        beta = torch.sigmoid(self.gate_n(q).squeeze(-1))

        proto = alpha * feat_g + beta * feat_n
        return proto, w_g


class CellMem(nn.Module):
    """
    CellMem core network operating on flattened node sequences.

    @param n_nodes: number of spatial nodes N
    @param seq_len: input window length T
    @param pred_len: prediction horizon (default 1)
    """

    def __init__(
        self,
        n_nodes: int,
        seq_len: int,
        pred_len: int = 1,
        adj_topk: int = 10,
        adj_rank: int = 8,
        self_loop_alpha: float = 0.2,
        d_query: int = 32,
        K_global: int = 16,
        K_node: int = 8,
        temperature: float = 1.0,
        memory_dropout: float = 0.1,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.seq_len = seq_len
        self.pred_len = pred_len

        self.backbone = DLinear(seq_len=seq_len, pred_len=pred_len, individual=False)
        self.memory = GlobalNodeProtoMemory(
            seq_len=seq_len,
            n_nodes=n_nodes,
            d_query=d_query,
            K_global=K_global,
            K_node=K_node,
            temperature=temperature,
        )
        self.mem_drop = nn.Dropout(memory_dropout) if memory_dropout > 0 else nn.Identity()
        self.mem_norm = nn.LayerNorm(n_nodes)
        self.adj = ProtoDrivenGraph(
            n_nodes, K=K_global, self_loop_alpha=self_loop_alpha, topk=adj_topk, rank=adj_rank
        )
        self.gate = ProtoAwareGate(n_nodes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        @param x: [B, T, N]
        @return: y [B, 1, N]
        """
        y_lin = self.backbone(x)
        proto, w_g = self.memory(x)
        proto = self.mem_drop(self.mem_norm(proto))
        y_lin = y_lin + proto.unsqueeze(1)

        A = self.adj(w_g)
        y_2d = y_lin.squeeze(1)
        y_agg = torch.bmm(A, y_2d.unsqueeze(-1)).squeeze(-1)
        residual = y_agg - y_2d
        gated_residual = self.gate(proto, residual)
        y_hat = y_2d + gated_residual
        return y_hat.unsqueeze(1)


class CellMemGrid(nn.Module):
    """
    Grid-shaped interface for cellular traffic tensors.

    @param seq_len: input window length
    @param H: grid height
    @param W: grid width
    """

    def __init__(self, seq_len: int, H: int, W: int, pred_len: int = 1, **kwargs):
        super().__init__()
        self.H = H
        self.W = W
        self.model = CellMem(n_nodes=H * W, seq_len=seq_len, pred_len=pred_len, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        @param x: [B, T, 1, H, W]
        @return: [B, 1, H, W]
        """
        B, S, C, H, W = x.shape
        y = self.model(x.view(B, S, H * W))
        return y[:, 0, :].view(B, 1, H, W)
