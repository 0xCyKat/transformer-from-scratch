from pathlib import Path

import torch

from transformer.transformer import Transformer
from utils.tokenizer import Tokenizer

text = ""
file_path = Path(__file__).parent / "sample.txt"
with open(file_path, 'r') as f:
    text = f.read()

sentences = text.splitlines(False)

tokenizer = Tokenizer()
tokenizer.fit(sentences)
transformed_sentences = tokenizer.transform(sentences)

transformed_sentences_tensor = [torch.tensor(sentence, dtype=torch.long) for sentence in transformed_sentences]

transformer = Transformer(
    n_encoders=2,
    n_decoders=2,
    vocab_len=tokenizer.__len__()
)

'''
    For testing
    TODO: To be replaced by training loop
'''
output = transformer(transformed_sentences_tensor, transformed_sentences_tensor, 3)
print(output.shape)