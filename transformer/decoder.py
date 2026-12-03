import torch
from torch import nn

from config import decoder_config

from .attention.attention import MultiHeadAttention


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.masked_att = MultiHeadAttention(
            n=decoder_config.heads,
            embed_len=decoder_config.embed_len,
            q_len=decoder_config.q_len,
            k_len=decoder_config.k_len,
            masked=True
        )

        self.norm1 = nn.LayerNorm(
            normalized_shape=decoder_config.embed_len
        )

        self.cross_attention = MultiHeadAttention(
            n=decoder_config.heads,
            embed_len=decoder_config.embed_len,
            q_len=decoder_config.q_len,
            k_len=decoder_config.k_len,
        )

        self.norm2 = nn.LayerNorm(
            normalized_shape=decoder_config.embed_len
        )

        self.ffn1 = nn.Linear(
            in_features=decoder_config.embed_len,
            out_features=decoder_config.ffn_hidden_size
        )

        self.ffn1_relu = nn.ReLU()

        self.ffn2 = nn.Linear(
            in_features=decoder_config.ffn_hidden_size,
            out_features=decoder_config.embed_len
        )

        self.norm3 = nn.LayerNorm(
            normalized_shape=decoder_config.embed_len
        )

    def forward(self, pos_enc_embeds, enc_output):
        masked_att_res = self.masked_att(pos_enc_embeds)
        norm1_res = self.norm1(torch.add(pos_enc_embeds, masked_att_res))

        cross_att_res = self.cross_attention(norm1_res, enc_output, cross=True)
        norm2_res = self.norm2(torch.add(cross_att_res, norm1_res))

        ffn1_res = self.ffn1_relu(self.ffn1(norm2_res))
        ffn2_res = self.ffn2(ffn1_res)

        norm3_res = self.norm3(torch.add(ffn2_res, norm2_res))

        return norm3_res
    

class Decoder(nn.Module):
    def __init__(self, n, vocab_size):
        super().__init__()

        self.token_embed_layer = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=decoder_config.embed_len
        )

        self.pos_embed_layer = nn.Embedding(
            num_embeddings=decoder_config.context_win,
            embedding_dim=decoder_config.embed_len
        )

        self.decoders = nn.ModuleList([DecoderBlock() for _ in range(n)])

        self.ffn = nn.Linear(
            in_features=decoder_config.embed_len,
            out_features=vocab_size
        )

    def forward(self, padded_sentence_tensor, enc_output):
        embeds = self.token_embed_layer(padded_sentence_tensor)
        positions = torch.arange(padded_sentence_tensor.shape[-1])
        pos_embeds = self.pos_embed_layer(positions)
        pos_enc_embeds = torch.add(embeds, pos_embeds)

        for decoder in self.decoders:
            pos_enc_embeds = decoder(pos_enc_embeds, enc_output)

        res = self.ffn(pos_enc_embeds)

        return res