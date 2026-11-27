from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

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
padded = pad_sequence(transformed_sentences_tensor, batch_first=True, padding_value=3)