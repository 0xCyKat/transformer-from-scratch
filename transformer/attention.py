import numpy as np
import torch
from torch import nn

from config import config


class SelfAttention(nn.Module):
    def __init__(self, v_len):
        super().__init__()

        self.q = nn.Linear(
            in_features=config.embed_len,
            out_features=config.q_len
        )

        self.k = nn.Linear(
            in_features=config.embed_len,
            out_features=config.k_len
        )

        self.v = nn.Linear(
            in_features=config.embed_len,
            out_features=v_len
        )

    def forward(self, pos_enc_embeds):

        q_mat = self.q(pos_enc_embeds)
        k_mat = self.k(pos_enc_embeds)
        v_mat = self.v(pos_enc_embeds)

        mat_mul = torch.matmul(q_mat, torch.transpose(k_mat, 2, 1))
        mat_mul = mat_mul/np.sqrt(config.k_len)

        sft = torch.softmax(mat_mul, dim=-1)

        res = torch.matmul(sft, v_mat)

        return res


class MultiHeadAttention(nn.Module):
    def __init__(self, n):
        assert n > 0, "Heads must be positive"
        assert config.embed_len % n == 0, "Embedding width must be divisible by the number of heads."
        super().__init__()

        self.v_len = int(config.embed_len/n)
        self.heads = nn.ModuleList([SelfAttention(self.v_len) for _ in range(n)])
                
        
    def forward(self, pos_enc_embeds):
        res: list[torch.Tensor] = []
        
        for head in self.heads:
            output = head(pos_enc_embeds)
            res.append(output)

        return torch.cat(res, dim=-1)