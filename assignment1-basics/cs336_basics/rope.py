import torch
from torch import nn
from einops import einsum


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None=None):
        """
        Construct the RoPE module and create buffers if needed.
        """
        super().__init__()
        # 𝜃𝑖,𝑘 = i/Θ^((2𝑘−2)/𝑑) for 𝑘 ∈ {1, …, 𝑑/2} 

        # size =(max_seq_len)
        positions=torch.arange(max_seq_len,device=device)
        #2k-2=0,2,4 with k=0..dk/2
        #size = (d_k // 2)
        freqs=1/theta**(torch.arange(0,d_k,2,device=device)/d_k)
        # size = (max_seq_len, d_k // 2)
        angles=einsum(positions,freqs,"pos, d -> pos d")
        cos=torch.cos(angles)
        sin=torch.sin(angles)
        self.register_buffer("cos",cos,persistent=False)
        self.register_buffer("sin",sin,persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
         Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape. 
         Note that you should tolerate 𝑥 with an arbitrary number of batch dimensions. You should assume
         that the token positions are a tensor of shape (..., seq_len) specifying the token positions of
         𝑥 along the sequence dimension.
        """
        sin_s = self.sin[token_positions]
        cos_s = self.cos[token_positions]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out = torch.empty_like(x)

        x_even_rot = x_even*cos_s-x_odd*sin_s
        x_odd_rot = x_even*sin_s+x_odd*cos_s
        out[..., 0::2] = x_even_rot
        out[..., 1::2] = x_odd_rot

        return out

