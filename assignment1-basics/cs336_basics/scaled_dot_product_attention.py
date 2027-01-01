import torch
from .softmax import softmax
from einops import einsum


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None=None) -> torch.Tensor:
    """
    Iplement the scaled dot-product attention function. Your implementation should
    handle keys and queries of shape (batch_size, ..., seq_len, d_k) and values of shape
    (batch_size, ..., seq_len, d_v), where ... represents any number of other batch-like
    dimensions (if provided). The implementation should return an output with the shape
    (batch_size, ..., seq_len, d_v). 
    """
    dk=k.shape[-1]
    assert dk == q.shape[-1]
    dk=float(dk)
    presoftmax=einsum(q,k,"b ... seq_q d_k, b ... seq_k d_k -> b ... seq_q seq_k")
    
    presoftmax=presoftmax/dk**0.5

    if mask is not None:
        presoftmax.masked_fill_(~mask,-torch.inf)
    return softmax(presoftmax,-1)@v