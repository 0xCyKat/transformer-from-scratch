import numpy as np
import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, embed_len, v_len, q_len, k_len, masked=False):
        super().__init__()

        self.q = nn.Linear(
            in_features=embed_len,
            out_features=q_len
        )

        self.k = nn.Linear(
            in_features=embed_len,
            out_features=k_len
        )

        self.v = nn.Linear(
            in_features=embed_len,
            out_features=v_len
        )

        self.q_len = q_len
        self.k_len = k_len
        self.masked = masked

    def apply_mask(self, mat_mul: torch.Tensor):
        mask = torch.zeros_like(mat_mul)
    
        for i in range(mat_mul.shape[-2]):
            j = i

            while j < mat_mul.shape[-1]-1:
                mask[:,i,j+1] = float('-inf')
                j = j + 1

        return torch.add(mask, mat_mul)

    def forward(self, pos_enc_embeds, enc_output=None, cross=False):
        q_mat = self.q(pos_enc_embeds)

        if cross:
            k_mat = self.k(enc_output)
            v_mat = self.v(enc_output)
        else:
            k_mat = self.k(pos_enc_embeds)
            v_mat = self.v(pos_enc_embeds)

        mat_mul = torch.matmul(q_mat, torch.transpose(k_mat, 2, 1))
        mat_mul = mat_mul/np.sqrt(self.k_len)

        if self.masked:
            mat_mul = self.apply_mask(mat_mul)

        sft = torch.softmax(mat_mul, dim=-1)
        res = torch.matmul(sft, v_mat)

        return res


class MultiHeadAttention(nn.Module):
    def __init__(self, n, embed_len, q_len, k_len, masked=False):
        assert n > 0, "Heads must be positive"
        assert embed_len % n == 0, "Embedding width must be divisible by the number of heads."
        super().__init__()

        self.v_len = int(embed_len/n)
        self.heads = nn.ModuleList([SelfAttention(embed_len, self.v_len, q_len, k_len, masked) for _ in range(n)])
                
        
    def forward(self, pos_enc_embeds, enc_output=None, cross=False):
        res: list[torch.Tensor] = []
        
        for head in self.heads:
            output = head(pos_enc_embeds, enc_output, cross)
            res.append(output)

        return torch.cat(res, dim=-1)

class GroupedQueryAttention(nn.Module):
    def __init__(self, embed_len, q_len):
        super().__init__()

        self.Wq = nn.Linear(
            in_features=embed_len,
            out_features=q_len
        )

    def forward(self, pos_enc_embed, k_mat, v_mat):
        q_mat = self.Wq(pos_enc_embed)

        scores = torch.matmul(q_mat, torch.transpose(k_mat, 2, 1))
        scores = scores / q_mat.size(-1)**0.5

        weights = torch.softmax(scores, dim=-1)

        res = torch.matmul(weights, v_mat)

        return res

class MultiHeadGQA(nn.Module):
    def __init__(self, n, embed_len, q_len, Wks, Wvs):
        super().__init__()

        num_groups = len(Wks)

        assert num_groups > 0 and len(Wvs) == num_groups
        assert n % num_groups == 0

        self.group_size = n // num_groups

        self.attns = nn.ModuleList([GroupedQueryAttention(embed_len, q_len) for _ in range(n)])

        self.Wks = nn.ParameterList(
            nn.Parameter(w.detach().clone()) for w in Wks
        )

        self.Wvs = nn.ParameterList(
            nn.Parameter(w.detach().clone()) for w in Wvs
        )

    def forward(self, pos_enc_embed):
        keys = [torch.nn.functional.linear(pos_enc_embed, wk) for wk in self.Wks]
        values = [torch.nn.functional.linear(pos_enc_embed, wv) for wv in self.Wvs]

        outputs = []
        for head_idx, attn in enumerate(self.attns):
            group_idx = head_idx // self.group_size
            outputs.append(
                attn(pos_enc_embed, keys[group_idx], values[group_idx])
            )

        return torch.cat(outputs, dim=-1)
