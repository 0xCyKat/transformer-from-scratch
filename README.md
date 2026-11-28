# Transformer From Scratch

![Project status: In progress](https://img.shields.io/badge/status-in%20progress-F59E0B)
![Built with PyTorch](https://img.shields.io/badge/built%20with-PyTorch-EE4C2C)

A from-scratch PyTorch implementation of the encoder–decoder Transformer. The `Transformer` module takes source and target token IDs and returns next-token logits for each target position.

The model uses a shared vocabulary with separate token embedding tables for the encoder and decoder. Both stacks use learned absolute position embeddings, similar to GPT-2.

> **Work in progress.** The model runs end to end on CPU. The sample script tokenizes and pads text. Padding masks, training, and autoregressive generation are pending.

## Architecture

<p align="center">
  <img src="docs/transformer-architecture.png" alt="Original Transformer architecture, with the encoder stack on the left and the decoder stack on the right" width="560">
</p>

This project follows the Transformer architecture shown in Figure 1 of [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).

For positional information, each stack adds vectors from its own learned absolute position embedding table (`nn.Embedding`) to its token embeddings. This is similar to GPT-2’s approach and replaces the original Transformer’s fixed sinusoidal positional encoding in this implementation.

## What’s built

| Component | Where to look |
| --- | --- |
| Simple tokenizer and vocabulary | [utils/tokenizer.py](utils/tokenizer.py) |
| Scaled dot-product attention, head concatenation, and causal masking | [transformer/attention.py](transformer/attention.py) |
| Encoder stack with learned token and position embeddings, self-attention, and feed-forward layers | [transformer/encoder.py](transformer/encoder.py) |
| Decoder stack with masked self-attention, encoder–decoder cross-attention, and a vocabulary projection after the final block | [transformer/decoder.py](transformer/decoder.py) |
| Encoder–decoder wrapper with a shared vocabulary size | [transformer/transformer.py](transformer/transformer.py) |
| Context windows, model dimensions, and head counts | [Encoder config](config/encoder_config.py) and [decoder config](config/decoder_config.py) |
| Sample text and padded batch preparation | [main.py](main.py) |

## What's Next

- Add padding masks so attention skips padded key positions.
- Implement the training loop with shifted targets and next-token loss.
- Implement autoregressive generation, one token at a time.

## Run the sample

From the project root, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
uv sync
uv run main.py
```

The project requires Python 3.12 or newer and uses the PyTorch CUDA 13.4 package index.
