from torch import nn
import torch

class Linear(nn.Module):

    def __init__(self, 
                 in_features: int, 
                 out_features: int,
                 device: torch.device | None=None,
                 dtype: torch.dtype | None=None):
        """
        Construct a linear transformation module.
        """
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty((out_features,in_features),device=device,dtype=dtype)
        )
        std=(2/(in_features+out_features))**0.5
        nn.init.trunc_normal_(self.weight,0,std,-3*std,3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the linear transformation to the input.
        """
        return x@self.weight.T

