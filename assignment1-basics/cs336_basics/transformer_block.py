import torch
from torch import nn
from .multihead_self_attention import MultiHeadSelfAttention 
from .swiglu import SwiGLU
from .rmsnorm import RMSNorm

class TransformerBlock(nn.Module):
    def __init__(self,
                 d_model: int,
                 num_heads: int,
                 d_ff: int,
                 max_seq_len: int,
                 theta: float,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
    
        super().__init__()
        self.attn=MultiHeadSelfAttention(d_model,num_heads,max_seq_len,theta,device,dtype)
        self.ffn=SwiGLU(d_model,d_ff,device,dtype)
        self.ln1=RMSNorm(d_model,device=device)
        self.ln2=RMSNorm(d_model,device=device)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        h1 = x + self.attn(self.ln1(x), token_positions=token_positions)
        h2 = h1 + self.ffn(self.ln2(h1))
        return h2

    

