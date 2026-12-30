import torch
from torch import nn
from einops import reduce, einsum

class RMSNorm(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 eps: float = 1e-5, 
                 device: torch.device | None=None, 
                 dtype: torch.dtype | None=None): 
        """
        Construct the RMSNorm module
        """
        super().__init__()
        self.weight=nn.Parameter(
            torch.ones(d_model,device=device,dtype=dtype)
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape.
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)
        #rms_a = torch.sqrt((x.pow(2).mean(dim=-1,keepdim=True))+self.eps)
        #result = (x*self.weight)/rms_a 
        mean_sq = reduce(x.pow(2), "... d -> ... 1", "mean")
        rms_a = torch.sqrt(mean_sq + self.eps)
        x_norm = x/rms_a
        result = einsum(x_norm, self.weight, "... d, d -> ... d")
        return result.to(in_dtype)