from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .decoder import Decoder
from .encoder import Encoder


class Transformer(nn.Module):
    def __init__(self, n_encoders, n_decoders, vocab_len):
        super().__init__()
    
        self.encoder = Encoder(
            vocab_len=vocab_len, 
            n=n_encoders
        )

        self.decoder = Decoder(
            vocab_size=vocab_len,
            n=n_decoders
        )

    def forward(self, src_tensor, tgt_tensor, pad_idx):
        src_tensor_padded = pad_sequence(src_tensor, batch_first=True, padding_value=pad_idx)
        tgt_tensor_padded = pad_sequence(tgt_tensor, batch_first=True, padding_value=pad_idx)

        enc_output = self.encoder(src_tensor_padded)
        dec_output = self.decoder(tgt_tensor_padded, enc_output)

        return dec_output


    