import torch
from torch import nn
from .linear import Linear
from einops import einsum

class SwiGLU(nn.Module):

    def __init__(self, 
                 d_model: int,
                 d_ff: int | None = None,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        """
        Construct the SwiGLU module
        """
        super().__init__()
        if d_ff is None:
            d_ff = round(int(8/3 * d_model)/64)*64
        self.w1=Linear(d_model, d_ff,device=device, dtype=dtype)
        self.w2=Linear(d_ff, d_model,device=device, dtype=dtype)
        self.w3=Linear(d_model, d_ff,device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape.
        """
        #𝑊2 (SiLU(𝑊1 𝑥) ⊙ 𝑊3𝑥)
        h1=self.w1(x)
        h2=h1*torch.sigmoid(h1)
        h3=self.w3(x)
        h4=h2*h3
        return self.w2(h4)






    