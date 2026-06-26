import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class RotaryEmbedding(nn.Module):
    """Precomputes and caches rotary positional embedding cos/sin tables.

    Unlike additive sinusoidal PE, RoPE encodes *relative* position directly
    into attention logits by rotating Q and K vectors. This gives the model a
    stronger inductive bias for temporal distance and generalizes better to
    unseen sequence lengths.
    """

    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)  # (max_len, dim // 2)
        # Duplicate to cover full dim for rotate_half pairing
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)  # (max_len, dim)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
        self.register_buffer("cos_cached", cos)
        self.register_buffer("sin_cached", sin)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: integer tensor of any shape → cos, sin of (*shape, dim)."""
        return self.cos_cached[positions], self.sin_cached[positions]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary embeddings. x: (B, nhead, T, head_dim), cos/sin broadcast."""
    return x * cos + _rotate_half(x) * sin


class MultiheadAttentionRoPE(nn.Module):
    """Multi-head attention with rotary position embeddings on Q and K."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor | None = None,
        sin_k: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T_q, _ = q.shape
        T_k = k.shape[1]

        q = self.q_proj(q).view(B, T_q, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).view(B, T_k, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).view(B, T_k, self.nhead, self.head_dim).transpose(1, 2)

        # Apply RoPE — unsqueeze for head broadcast: (B, T, dim) → (B, 1, T, dim)
        q = _apply_rotary_emb(q, cos_q.unsqueeze(1), sin_q.unsqueeze(1))
        if cos_k is not None:
            k = _apply_rotary_emb(k, cos_k.unsqueeze(1), sin_k.unsqueeze(1))
        else:
            k = _apply_rotary_emb(k, cos_q.unsqueeze(1), sin_q.unsqueeze(1))

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            # key_padding_mask: (B, T_k) True=ignore → (B, 1, 1, T_k)
            attn = attn.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T_q, -1)
        return self.out_proj(out)


class GatedTransformerDecoderLayer(nn.Module):
    """Transformer decoder layer with a learnable gate on cross-attention.

    The gate is initialized to zero so the network starts as a pose-only model
    and gradually learns to incorporate cross-modal features, preventing random
    cross-attention projections from corrupting the pose stream early in training.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        use_rope: bool = False,
        use_adaln: bool = False,
    ):
        super().__init__()
        self.use_rope = use_rope
        self.use_adaln = use_adaln

        if use_rope:
            self.self_attn = MultiheadAttentionRoPE(d_model, nhead, dropout=dropout)
            self.cross_attn = MultiheadAttentionRoPE(d_model, nhead, dropout=dropout)
        else:
            self.self_attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )
            self.cross_attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        # Scalar gate initialized to zero — cross-attention contributes
        # nothing at init, protecting the pose stream from random noise.
        self.cross_gate = nn.Parameter(torch.zeros(1))

        if use_adaln:
            # 3 norms × (γ, β) = 6 modulation vectors of dim d_model.
            # Zero-init so the layer starts as standard LayerNorm ((1+0)*x + 0).
            self.adaln_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_model, 6 * d_model),
            )
            nn.init.zeros_(self.adaln_proj[-1].weight)
            nn.init.zeros_(self.adaln_proj[-1].bias)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
        rope_cos_q: torch.Tensor | None = None,
        rope_sin_q: torch.Tensor | None = None,
        rope_cos_k: torch.Tensor | None = None,
        rope_sin_k: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        def _self_attn(x, mask):
            if self.use_rope:
                return self.self_attn(
                    x, x, x, rope_cos_q, rope_sin_q, key_padding_mask=mask
                )
            return self.self_attn(x, x, x, key_padding_mask=mask)[0]

        def _cross_attn(q, kv, mask):
            if self.use_rope:
                return self.cross_attn(
                    q,
                    kv,
                    kv,
                    rope_cos_q,
                    rope_sin_q,
                    rope_cos_k,
                    rope_sin_k,
                    key_padding_mask=mask,
                )
            return self.cross_attn(q, kv, kv, key_padding_mask=mask)[0]

        # Compute AdaLN modulation: (B, d_model) → 6 × (B, 1, d_model)
        if self.use_adaln:
            mod = self.adaln_proj(cond).unsqueeze(1)
            g1, b1, g2, b2, g3, b3 = mod.chunk(6, dim=-1)

        # Post-norm: add residual then normalize
        tgt2 = _self_attn(tgt, tgt_key_padding_mask)
        tgt = self.norm1(tgt + self.dropout1(tgt2))
        if self.use_adaln:
            tgt = (1 + g1) * tgt + b1

        tgt2 = _cross_attn(tgt, memory, memory_key_padding_mask)
        tgt = self.norm2(tgt + self.cross_gate * self.dropout2(tgt2))
        if self.use_adaln:
            tgt = (1 + g2) * tgt + b2

        tgt2 = self.linear2(self.dropout(nn.functional.gelu(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout3(tgt2))
        if self.use_adaln:
            tgt = (1 + g3) * tgt + b3

        return tgt


class TransformerEncoderLayerRoPE(nn.Module):
    """Transformer encoder layer with optional RoPE and/or AdaLN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        use_rope: bool = True,
        use_adaln: bool = False,
    ):
        super().__init__()
        self.use_rope = use_rope
        self.use_adaln = use_adaln

        if use_rope:
            self.self_attn = MultiheadAttentionRoPE(d_model, nhead, dropout=dropout)
        else:
            self.self_attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if use_adaln:
            # 2 norms × (γ, β) = 4 modulation vectors
            self.adaln_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_model, 4 * d_model),
            )
            nn.init.zeros_(self.adaln_proj[-1].weight)
            nn.init.zeros_(self.adaln_proj[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        def _self_attn(q, mask):
            if self.use_rope:
                return self.self_attn(q, q, q, cos, sin, key_padding_mask=mask)
            return self.self_attn(q, q, q, key_padding_mask=mask)[0]

        if self.use_adaln:
            mod = self.adaln_proj(cond).unsqueeze(1)
            g1, b1, g2, b2 = mod.chunk(4, dim=-1)

        x2 = _self_attn(x, src_key_padding_mask)
        x = self.norm1(x + self.dropout1(x2))
        if self.use_adaln:
            x = (1 + g1) * x + b1
        x2 = self.linear2(self.dropout(nn.functional.gelu(self.linear1(x))))
        x = self.norm2(x + self.dropout2(x2))
        if self.use_adaln:
            x = (1 + g2) * x + b2
        return x


class ForcePredictor(nn.Module):
    """Predicts 3D joint reaction forces from SMPL pose sequences.

    Uses a joint query token as conditioning so a single model handles
    hip, knee, and shoulder predictions. Each training sample conditions
    on whatever joint has ground-truth force labels.

    When use_vjepa=True, uses a decoder-style architecture: each transformer
    layer has self-attention over pose tokens followed by cross-attention to
    temporally-aligned VJEPA video tokens. This lets visual context inform
    the pose representation at every layer depth.
    """

    def __init__(
        self,
        pose_dim: int = 646,
        shape_dim: int = 10,
        num_joints: int = 2,
        num_sides: int = 2,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        dropout: float = 0.1,
        use_vjepa: bool = False,
        vjepa_dim: int = 1024,
        text_embed_dim: int = 384,
        joint_embed_dim: int = 16,
        side_embed_dim: int = 8,
        use_rope: bool = False,
        use_adaln: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_vjepa = use_vjepa
        self.use_rope = use_rope
        self.use_adaln = use_adaln

        # Conditioning embeddings (small dims — concatenated, not added)
        self.joint_embed = nn.Embedding(num_joints, joint_embed_dim)
        self.side_embed = nn.Embedding(num_sides, side_embed_dim)

        cond_dim = shape_dim + text_embed_dim + joint_embed_dim + side_embed_dim

        # Input projection always includes static features so the conv stem
        # and early layers see the full context (activity, shape, joint, side).
        self.input_proj = nn.Linear(pose_dim + cond_dim, d_model)

        if use_adaln:
            # Split conditioning: regime (joint+side) and text get separate
            # encoders before being additively combined. Shape is excluded —
            # it stays in the stem concat but doesn't drive AdaLN.
            #
            # Regime encoder: small MLP to capture joint×side interactions.
            # Only 4 possible input combinations → near-zero overfit risk.
            regime_dim = joint_embed_dim + side_embed_dim
            self.regime_encoder = nn.Sequential(
                nn.Linear(regime_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            # Text encoder: projects frozen sentence embedding to d_model.
            # Modality dropout is applied upstream in the training loop
            # (drop_text_prob), so both stem and AdaLN see the same mask.
            self.text_encoder = nn.Sequential(
                nn.Linear(text_embed_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )

        # Local temporal convolutions for offline sequence modeling — capture
        # short-range dynamics before the transformer sees the sequence.
        # Symmetric padding preserves sequence length, and the residual keeps
        # gradient flow easy.
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=1),
            nn.GELU(),
        )
        self.conv_norm = nn.LayerNorm(d_model)

        # Positional encoding
        if use_rope:
            self.rope = RotaryEmbedding(d_model // n_heads)
        else:
            self.pos_enc = SinusoidalPositionalEncoding(d_model)

        if use_vjepa:
            # VJEPA projection + positional encoding for video tokens
            self.vjepa_proj = nn.Sequential(
                nn.Linear(vjepa_dim, d_model),
                nn.LayerNorm(d_model),
            )

            # Decoder-style: self-attn + gated cross-attn at every layer
            self.temporal_decoder = nn.ModuleList(
                [
                    GatedTransformerDecoderLayer(
                        d_model,
                        n_heads,
                        dim_feedforward=d_model * 4,
                        dropout=dropout,
                        use_rope=use_rope,
                        use_adaln=use_adaln,
                    )
                    for _ in range(n_layers)
                ]
            )
        else:
            if use_rope or use_adaln:
                self.temporal_encoder = nn.ModuleList(
                    [
                        TransformerEncoderLayerRoPE(
                            d_model,
                            n_heads,
                            dim_feedforward=d_model * 4,
                            dropout=dropout,
                            use_rope=use_rope,
                            use_adaln=use_adaln,
                        )
                        for _ in range(n_layers)
                    ]
                )
            else:
                # Encoder-only when no video features
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=d_model * 4,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                )
                self.temporal_encoder = nn.TransformerEncoder(
                    encoder_layer, num_layers=n_layers
                )

        # Separate output heads for staged training
        self.mu_head = nn.Linear(d_model, 3)
        self.log_var_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        # Initialize to σ ≈ 0.37 BW — reasonable prior for BW-normalized forces
        self.log_var_head[-1].bias.data.fill_(-2.0)

    def forward(
        self,
        pose: torch.Tensor,
        shape: torch.Tensor,
        text_emb: torch.Tensor,
        joint_id: torch.Tensor,
        side_id: torch.Tensor,
        mask: torch.Tensor | None = None,
        vjepa: torch.Tensor | None = None,
        vjepa_mask: torch.Tensor | None = None,
        vjepa_frame_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pose: (B, T, 646) standard motion representation — root kinematics,
                  6D joint rotations, relative joint positions and velocities.
            shape: (B, 10) SMPL shape parameters.
            text_emb: (B, 384) frozen sentence embedding for activity+param label.
            joint_id: (B,) joint index (0=hip, 1=knee).
            side_id: (B,) implant side (0=left, 1=right).
            mask: (B, T) bool, True = valid frame. Padded frames are masked
                  in the transformer's self-attention.
            vjepa: (B, V, 1024) temporally-ordered VJEPA tokens (optional).
            vjepa_mask: (B, V) bool, True = valid token (optional).
            vjepa_frame_pos: (B, V) frame position of each VJEPA token, used
                  for positional encoding alignment (optional).

        Returns:
            mu: (B, T, 3) predicted mean forces.
            log_var: (B, T, 3) predicted log-variance (clamped for stability).
        """
        B, T, _ = pose.shape

        # Encode conditioning embeddings
        joint_emb = self.joint_embed(joint_id)  # (B, joint_embed_dim)
        side_emb = self.side_embed(side_id)  # (B, side_embed_dim)

        # Static features are always concatenated into the input so the conv
        # stem sees the full context.  AdaLN adds deeper modulation on top.
        static = torch.cat([shape, text_emb, joint_emb, side_emb], dim=-1)
        static_rep = static.unsqueeze(1).expand(-1, T, -1)  # (B, T, cond_dim)
        x = self.input_proj(torch.cat([pose, static_rep], dim=-1))  # (B, T, d_model)

        if self.use_adaln:
            regime = torch.cat([joint_emb, side_emb], dim=-1)
            cond_regime = self.regime_encoder(regime)  # (B, d_model)
            cond_text = self.text_encoder(text_emb)  # (B, d_model)
            cond = cond_regime + cond_text  # (B, d_model)
            # Expose branch norms for monitoring (detached, no grad impact)
            self._cond_regime_norm = cond_regime.detach().norm(dim=-1).mean()
            self._cond_text_norm = cond_text.detach().norm(dim=-1).mean()
        else:
            cond = None

        # Local temporal conv with residual — enriches each frame with
        # local dynamics before the transformer models global context.
        x = self.conv_norm(x + self.local_conv(x.transpose(1, 2)).transpose(1, 2))

        # Positional encoding
        rope_cos = rope_sin = None
        if self.use_rope:
            positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
            rope_cos, rope_sin = self.rope(positions)  # (B, T, head_dim)
        else:
            x = self.pos_enc(x)

        # Build padding mask (True = ignore for PyTorch transformers)
        tgt_key_padding_mask = ~mask if mask is not None else None

        if self.use_vjepa:
            vjepa_cos = vjepa_sin = None

            if vjepa is not None:
                v = self.vjepa_proj(vjepa)  # (B, V, d_model)

                if self.use_rope:
                    # RoPE cos/sin for VJEPA tokens at their frame positions
                    if vjepa_frame_pos is not None:
                        vjepa_cos, vjepa_sin = self.rope(vjepa_frame_pos.long())
                    else:
                        V = v.shape[1]
                        vjepa_pos = (
                            torch.arange(V, device=v.device).unsqueeze(0).expand(B, -1)
                        )
                        vjepa_cos, vjepa_sin = self.rope(vjepa_pos)
                else:
                    # Add sinusoidal PE aligned to VJEPA frame positions
                    if vjepa_frame_pos is not None:
                        v = v + self.pos_enc.pe[0, vjepa_frame_pos.long()]
                    else:
                        v = self.pos_enc(v)

                memory_key_padding_mask = (
                    ~vjepa_mask if vjepa_mask is not None else None
                )
            else:
                # No VJEPA features at inference — use an unmasked zero-valued
                # dummy token. Cross-attention output will be near-zero (just
                # bias terms), and the gate keeps the contribution negligible.
                # Cannot use a fully-masked token: softmax over all -inf → NaN.
                v = torch.zeros(B, 1, self.d_model, device=x.device, dtype=x.dtype)
                memory_key_padding_mask = None
                if self.use_rope:
                    vjepa_cos, vjepa_sin = self.rope(
                        torch.zeros(B, 1, device=x.device, dtype=torch.long)
                    )

            for layer in self.temporal_decoder:
                kwargs = dict(
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                )
                if self.use_rope:
                    kwargs.update(
                        rope_cos_q=rope_cos,
                        rope_sin_q=rope_sin,
                        rope_cos_k=vjepa_cos,
                        rope_sin_k=vjepa_sin,
                    )
                if self.use_adaln:
                    kwargs["cond"] = cond
                x = layer(x, v, **kwargs)
        else:
            if self.use_rope or self.use_adaln:
                for layer in self.temporal_encoder:
                    kwargs = dict(src_key_padding_mask=tgt_key_padding_mask)
                    if self.use_rope:
                        kwargs.update(cos=rope_cos, sin=rope_sin)
                    if self.use_adaln:
                        kwargs["cond"] = cond
                    x = layer(x, **kwargs)
            else:
                x = self.temporal_encoder(x, src_key_padding_mask=tgt_key_padding_mask)

        # Predict forces — separate heads for staged training
        mu = self.mu_head(x)  # (B, T, 3)
        log_var = self.log_var_head(x).clamp(-10, 5)  # (B, T, 3)

        return mu, log_var
