import numpy as np
import torch
from torch import nn


class RoPESelfAttention(nn.Module):
    def __init__(self, embed_len, q_len, k_len, v_len):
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

        self.k_len = k_len

    def apply_rotation(self, mat):
        d = mat.shape[-1]
        
        g1 = mat[:, :, 0::2]
        g2 = -mat[:, :, 1::2]

        mat2 = torch.empty_like(mat)
        mat2[:, :, 0::2] = g2
        mat2[:, :, 1::2] = g1

        ang_mat = torch.empty_like(mat)

        for m in range(ang_mat.shape[-2]):
            for i in range(d):
                ang_mat[:, m, i] = m * np.pow(10000, -(2*(i//2))/d)


        cos_grp = mat * torch.cos(ang_mat)
        sine_grp = mat2 * torch.sin(ang_mat)

        return cos_grp + sine_grp

    def forward(self, token_embed):
        q_mat = self.q(token_embed)
        k_mat = self.k(token_embed)
        v_mat = self.v(token_embed)

        q_rot = self.apply_rotation(q_mat)
        k_rot = self.apply_rotation(k_mat)

        scores = torch.matmul(q_rot, torch.transpose(k_rot, 2, 1))
        scores = scores / self.k_len ** 0.5

        return torch.matmul(torch.softmax(scores, dim=-1), v_mat)