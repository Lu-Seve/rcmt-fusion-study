"""P2 isolation control. Reapply after constructing a fresh model."""
from torch import nn


def fix_attention(model: nn.Module) -> nn.Module:
    """Keep [B,1,50] inputs and interpret axis 0 as subjects, not tokens."""
    attn = model.transformer.multihead_attn
    if not isinstance(attn, nn.MultiheadAttention) or (attn.embed_dim, attn.num_heads) != (50, 2):
        raise ValueError("Expected RCMT PPMI attention width 50 and 2 heads")
    attn.batch_first = True
    return model
