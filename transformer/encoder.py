import torch
from torch import nn

from config import encoder_config

from .attention.attention import MultiHeadAttention


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            n=encoder_config.heads,
            embed_len=encoder_config.embed_len,
            q_len=encoder_config.q_len,
            k_len=encoder_config.k_len,
        )

        self.norm1 = nn.LayerNorm(
            normalized_shape=encoder_config.embed_len
        )

        self.ffn1 = nn.Linear(
            in_features=encoder_config.embed_len,
            out_features=encoder_config.ffn_hidden_size
        )
        self.ffn1_relu = nn.ReLU()

        self.ffn2 = nn.Linear(
            in_features=encoder_config.ffn_hidden_size,
            out_features=encoder_config.embed_len
        )

        self.norm2 = nn.LayerNorm(
            normalized_shape=encoder_config.embed_len
        )


    def forward(self, pos_enc_embeds):
        att_res = self.self_attention(pos_enc_embeds)
        norm_res1 = self.norm1(torch.add(pos_enc_embeds, att_res))

        ffn1_res = self.ffn1_relu(self.ffn1(norm_res1))
        ffn2_res = self.ffn2(ffn1_res)

        norm_res2 = self.norm2(torch.add(norm_res1, ffn2_res))

        return norm_res2


class Encoder(nn.Module):
    def __init__(self, n, vocab_len):
        super().__init__()
        
        self.token_embed_layer = nn.Embedding(
            num_embeddings=vocab_len,
            embedding_dim=encoder_config.embed_len,
        )

        self.pos_embed_layer = nn.Embedding(
            num_embeddings=encoder_config.context_win,
            embedding_dim=encoder_config.embed_len
        )

        self.encoders = nn.ModuleList([EncoderBlock() for _ in range(n)])


    def forward(self, padded_sentence_tensor):
        embeds = self.token_embed_layer(padded_sentence_tensor)
        positions = torch.arange(padded_sentence_tensor.shape[-1])
        pos_embeds = self.pos_embed_layer(positions)
        pos_enc_embeds = torch.add(embeds, pos_embeds)

        for encoder in self.encoders:
            pos_enc_embeds = encoder(pos_enc_embeds)

        return pos_enc_embeds