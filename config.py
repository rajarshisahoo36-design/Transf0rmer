from dataclasses import dataclass


@dataclass
class Config:
    vocab_size: int = 256        # Updated automatically once data.py counts unique tokens
    block_size: int = 128        # Max tokens the model reads at once (context window)
    embed_dim: int = 128         # Vector size representing each token
    num_heads: int = 4           # Attention heads (must divide embed_dim evenly)
    num_layers: int = 4          # Stacked Transformer blocks
    dropout: float = 0.1         # Randomly drops connections to reduce overfitting

    # Training settings
    batch_size: int = 32         # Sequences processed together per step
    learning_rate: float = 3e-4  # Step size for updating weights
    max_steps: int = 2000        # Total training iterations
    eval_interval: int = 200     # How often to check validation loss
    seed: int = 42               # Fixed random seed for reproducible runs

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.vocab_size <= 0 or self.block_size <= 0 or self.batch_size <= 0:
            raise ValueError("vocab_size, block_size, and batch_size must be positive")


if __name__ == "__main__":
    cfg = Config()
    print(f"Config OK | head_dim={cfg.head_dim} | {cfg}")