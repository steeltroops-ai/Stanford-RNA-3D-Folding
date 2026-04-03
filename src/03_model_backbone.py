import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding. Input: [seq, batch, d_model]."""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0)]


class PairwiseOuterProduct(nn.Module):
    """
    Constructs a 2D pairwise distogram [batch, seq, seq, d_pair] from 1D embeddings.

    MEMORY NOTE: This is O(N^2) in sequence length.
    At seq_len=150, d_pair=32, batch=4: 150*150*32*4 = 27MB. Safe.
    At seq_len=500, d_pair=64, batch=8: 500*500*64*8 = 1.6GB. OOM on CPU.
    Always call with truncated sequences (see CPU_MAX_SEQ_LEN in 02_data_pipeline.py).
    """
    def __init__(self, d_model, d_pair=32):
        super().__init__()
        self.left_proj  = nn.Linear(d_model, d_pair)
        self.right_proj = nn.Linear(d_model, d_pair)
        self.pair_norm  = nn.LayerNorm(d_pair)

    def forward(self, x1d):
        # x1d: [batch, seq_len, d_model]
        left  = self.left_proj(x1d)   # [batch, seq_len, d_pair]
        right = self.right_proj(x1d)  # [batch, seq_len, d_pair]
        # Outer sum: [batch, seq_len, seq_len, d_pair]
        pairs = left.unsqueeze(2) + right.unsqueeze(1)
        return self.pair_norm(pairs)


class RNA3DTransformer(nn.Module):
    """
    Recycling Transformer for RNA 3D coordinate prediction.

    CPU-safe defaults: d_model=64, nhead=4, num_layers=2, d_pair=32, num_recycles=1
    GPU production:    d_model=128, nhead=8, num_layers=4, d_pair=64, num_recycles=3

    The factory function `build_model()` selects the right config automatically.
    """
    def __init__(
        self,
        vocab_size=5,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        d_pair=32,
        num_recycles=1,
    ):
        super().__init__()
        self.d_model      = d_model
        self.d_pair       = d_pair
        self.num_recycles = num_recycles

        self.embedding    = nn.Embedding(vocab_size, d_model)
        self.pos_encoder  = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN: more stable gradients
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.pair_extractor     = PairwiseOuterProduct(d_model, d_pair=d_pair)
        self.coord_state_encoder = nn.Linear(3, d_model)

        fused_dim = d_model + d_pair
        self.geometric_physics_head = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.SiLU(),
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 3),  # Δx, Δy, Δz
        )

    def forward(self, src: torch.Tensor, src_key_padding_mask=None) -> torch.Tensor:
        """
        Args:
            src: [batch_size, seq_len] integer token tensor
            src_key_padding_mask: [batch_size, seq_len] bool mask (True = pad)
        Returns:
            coords: [batch_size, seq_len, 3]
        """
        batch_size, seq_len = src.shape
        device = src.device

        # 1D base embeddings
        x = self.embedding(src) * math.sqrt(self.d_model)  # [batch, seq, d_model]
        x = x.transpose(0, 1)          # [seq, batch, d_model] for PE
        x = self.pos_encoder(x)
        src_emb_base = x.transpose(0, 1)  # [batch, seq, d_model]

        # Initialize coords at origin
        current_coords = torch.zeros((batch_size, seq_len, 3), device=device)

        for _ in range(self.num_recycles):
            # Fuse spatial state back into sequence track
            spatial_state = self.coord_state_encoder(current_coords)
            recycled_emb  = src_emb_base + spatial_state

            # Transformer over sequence
            out_1d = self.transformer_encoder(
                recycled_emb,
                src_key_padding_mask=src_key_padding_mask,
            )  # [batch, seq, d_model]

            # 2D pairwise distogram -> collapse to sequence track (mean = scale invariant)
            pair_2d      = self.pair_extractor(out_1d)        # [batch, seq, seq, d_pair]
            pair_context = pair_2d.mean(dim=2)                # [batch, seq, d_pair]

            # Predict coordinate deltas
            fused_context  = torch.cat([out_1d, pair_context], dim=-1)
            spatial_deltas = self.geometric_physics_head(fused_context)
            current_coords = current_coords + spatial_deltas

        return current_coords


def build_model(device_type='cpu'):
    """
    Returns a device-appropriate RNA3DTransformer.

    CPU: smaller model (safe for 8-16GB RAM, seq_len<=150)
    GPU: full-capacity model (for seq_len<=512)
    """
    if device_type == 'cuda':
        model = RNA3DTransformer(
            d_model=128, nhead=8, num_layers=4,
            dim_feedforward=512, d_pair=64, num_recycles=3,
        )
        label = "GPU (d_model=128, nhead=8, layers=4, recycles=3)"
    else:
        model = RNA3DTransformer(
            d_model=64, nhead=4, num_layers=2,
            dim_feedforward=256, d_pair=32, num_recycles=1,
        )
        label = "CPU (d_model=64, nhead=4, layers=2, recycles=1)"

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model config: {label}")
    print(f"Parameters  : {param_count:,}")
    return model


if __name__ == '__main__':
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Architecture smoke test on {device}")

    model = build_model(device.type)

    batch_size, seq_len = 2, 50
    dummy = torch.randint(0, 5, (batch_size, seq_len))
    out   = model(dummy)
    assert out.shape == (batch_size, seq_len, 3), f"Shape mismatch: {out.shape}"
    print(f"Forward pass: {dummy.shape} -> {out.shape} OK")
