import torch
from torch import nn
from .linear import Linear
from .scaled_dot_product_attention import scaled_dot_product_attention
from einops import rearrange

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 num_heads: int,
                 device: torch.device | None=None, 
                 dtype: torch.dtype | None=None):
        super().__init__()
        assert d_model % num_heads == 0
        d_k=d_model // num_heads
        d_v=d_k
        self.num_heads=num_heads
        self.q_proj = Linear(d_model,num_heads*d_k,device,dtype)
        self.k_proj = Linear(d_model,num_heads*d_k,device,dtype)
        self.v_proj = Linear(d_model,num_heads*d_v,device,dtype)
        self.o_proj = Linear(num_heads*d_v,d_model,device,dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = rearrange(q,"... seq (head d_k) -> ... head seq d_k", head=self.num_heads)
        k = rearrange(k,"... seq (head d_k) -> ... head seq d_k", head=self.num_heads)
        v = rearrange(v,"... seq (head d_v) -> ... head seq d_v", head=self.num_heads)

        seq_len = q.shape[-2]
        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device))

        multihead=scaled_dot_product_attention(q,k,v,mask)
        multihead=rearrange(multihead, "... head seq d_v -> ... seq (head d_v)", head=self.num_heads)
        return self.o_proj(multihead)



