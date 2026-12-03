import torch
from torch import nn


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
