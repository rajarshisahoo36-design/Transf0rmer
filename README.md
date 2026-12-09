# Mini-Transformer from Scratch (PyTorch)

A decoder-only Transformer language model built completely from scratch in pure PyTorch—no pre-built LLM wrappers or high-level training APIs. Trained from random weights to predict the next token and generate coherent short text.

## Project Architecture & Team Split

The codebase is split into two independent modules connected by a shared `Config` contract:

| Track | Owner | Branch | Files | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| **Data & Training ("The Teacher")** | `<Your Name>` | `data-and-training` | `data.py`, `train.py` | Dataset loading, tokenization (`encode`/`decode`), batching, training loop, validation, and checkpoint saving |
| **Model & Generation ("The Brain")** | `<Friend's Name>` | `model-brain` | `model.py`, `generate.py` | Token/positional embeddings, causal self-attention, Transformer blocks, and autoregressive text generation |
| **Shared** | Both | `main` | `config.py`, `README.md` | Hyperparameters, tensor interface contract, and project documentation |

## Repository Structure (Phase 1)

```text
mini-transformer/
├── config.py          # Shared hyperparameters and validation
├── data.py            # Dataset ingestion, tokenizer, and batch generator
├── train.py           # Training loop, loss tracking, and checkpointing
├── model.py           # Transformer architecture (Attention + FFN blocks)
├── generate.py        # Text generation / sampling from a trained checkpoint
├── requirements.txt   # Python dependencies
├── CONTRIBUTING.md    # Team workflow, interface contract, and test checklist
└── README.md          # Project overview and setup guide
