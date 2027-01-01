import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max_x=x.amax(dim=dim,keepdim=True)
    shifted_x=x-max_x
    exp_x=shifted_x.exp()
    sum_exp = exp_x.sum(dim=dim,keepdim=True)
    return exp_x/sum_exp
