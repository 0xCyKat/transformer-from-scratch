# Transformer From Scratch

![Project status: In progress](https://img.shields.io/badge/status-in%20progress-F59E0B)
![Built with PyTorch](https://img.shields.io/badge/built%20with-PyTorch-EE4C2C)

A hands-on PyTorch implementation of the Transformer, built one component at a time to understand how token IDs turn into contextual representations.

> **Work in progress.** The encoder components are implemented. The current demo prepares a padded batch from sample text. The decoder and training loop are still ahead.

## Architecture

<p align="center">
  <img src="docs/transformer-architecture.png" alt="Original Transformer architecture, with the encoder stack on the left and the decoder stack on the right" width="560">
</p>

Architecture reference: Figure 1 from [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). The current project focuses on the encoder shown on the left.

## What’s built

| Component | Where to look |
| --- | --- |
| Simple tokenizer and vocabulary | [utils/tokenizer.py](utils/tokenizer.py) |
| Scaled dot-product attention and multiple heads | [transformer/attention.py](transformer/attention.py) |
| Learned token and position embeddings, residual connections, LayerNorm, and feed-forward layers | [transformer/encoder.py](transformer/encoder.py) |
| Model dimensions and head count | [config/config.py](config/config.py) |
| Sample text and padded batch preparation | [main.py](main.py) |

## Run the sample

From the project root, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
uv sync
uv run main.py
```

The project requires Python 3.12 or newer and uses the PyTorch CUDA 13.4 package index. The script reads [sample.txt](sample.txt), builds a vocabulary, and pads the tokenized sentences into a batch.
