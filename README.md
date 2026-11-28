# Transformer From Scratch

![Project status: In progress](https://img.shields.io/badge/status-in%20progress-F59E0B)
![Built with PyTorch](https://img.shields.io/badge/built%20with-PyTorch-EE4C2C)

A hands-on PyTorch implementation of the Transformer, built one component at a time to understand how source and target token IDs turn into next-token logits.

> **Work in progress.** The encoder and decoder are implemented. The sample script prepares a padded batch from sample text. The training and generation loops are pending.

## Architecture

<p align="center">
  <img src="docs/transformer-architecture.png" alt="Original Transformer architecture, with the encoder stack on the left and the decoder stack on the right" width="560">
</p>

This project follows the Transformer architecture shown in Figure 1 of [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).

## What’s built

| Component | Where to look |
| --- | --- |
| Simple tokenizer and vocabulary | [utils/tokenizer.py](utils/tokenizer.py) |
| Scaled dot-product attention, head concatenation, and causal masking | [transformer/attention.py](transformer/attention.py) |
| Encoder stack with learned token and position embeddings, self-attention, and feed-forward layers | [transformer/encoder.py](transformer/encoder.py) |
| Decoder stack with masked self-attention, encoder–decoder cross-attention, and a vocabulary projection after the final block | [transformer/decoder.py](transformer/decoder.py) |
| Context windows, model dimensions, and head counts | [Encoder config](config/encoder_config.py) and [decoder config](config/decoder_config.py) |
| Sample text and padded batch preparation | [main.py](main.py) |

## Run the sample

From the project root, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
uv sync
uv run main.py
```

The project requires Python 3.12 or newer and uses the PyTorch CUDA 13.4 package index. The script reads [sample.txt](sample.txt), builds a vocabulary, and pads the tokenized sentences into a batch.
