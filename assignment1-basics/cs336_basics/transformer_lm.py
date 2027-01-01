import torch
from torch import nn
from .transformer_block import TransformerBlock
from .embedding import Embedding
from .rmsnorm import RMSNorm
from .linear import Linear
from .softmax import softmax

class TransformerLM(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 d_model: int,
                 num_layers: int,
                 num_heads: int,
                 d_ff: int,
                 max_seq_len: int,
                 theta: float,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.token_embeddings=Embedding(vocab_size,d_model,device,dtype)
        self.layers=nn.ModuleList([
            TransformerBlock(d_model,num_heads,d_ff,max_seq_len,theta,device,dtype) for _ in range(num_layers)
        ])
        self.ln_final=RMSNorm(d_model,device=device,dtype=dtype)
        self.lm_head=Linear(d_model,vocab_size,device,dtype)

    def forward(self, tokenids: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        embeds=self.token_embeddings(tokenids)
        in_tb=embeds
        for layer in self.layers:
            in_tb=layer(in_tb, token_positions=token_positions)
        out_ln_final=self.ln_final(in_tb)
        out_lm_head=self.lm_head(out_ln_final)
        return out_lm_head

