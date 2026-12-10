from __future__ import annotations

import json
import logging
import tempfile
import urllib.request
from pathlib import Path
from typing import Literal, Sequence

import torch

from config import Config

logger = logging.getLogger(__name__)

DATASET_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DEFAULT_DATA_PATH = Path("data/input.txt")

Split = Literal["train", "val"]


def load_text(
    data_path: Path = DEFAULT_DATA_PATH,
    url: str = DATASET_URL,
    timeout_sec: float = 30.0,
) -> str:
    """Load corpus text from disk, downloading atomically on first run."""
    data_path = Path(data_path)

    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading dataset from %s to %s", url, data_path)

        tmp_path: Path | None = None
        try:
            with urllib.request.urlopen(url, timeout=timeout_sec) as response:
                payload = response.read()
            if not payload:
                raise RuntimeError(f"Downloaded empty payload from {url}")

            # Write to a temp file in the same directory, then atomically rename.
            # Prevents a half-downloaded/corrupted file if interrupted.
            with tempfile.NamedTemporaryFile(
                dir=data_path.parent, delete=False
            ) as tmp_file:
                tmp_file.write(payload)
                tmp_path = Path(tmp_file.name)

            tmp_path.replace(data_path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    text = data_path.read_text(encoding="utf-8")
    if not text:
        raise ValueError(f"Dataset file at {data_path} is empty.")
    return text


class CharTokenizer:
    """Character-level tokenizer with explicit unknown-token handling and versioned serialization."""

    SCHEMA_VERSION: int = 1
    UNK_TOKEN: str = "<UNK>"

    def __init__(self, tokens: Sequence[str], unk_token: str = UNK_TOKEN) -> None:
        if not tokens:
            raise ValueError("Tokenizer vocabulary cannot be empty.")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Tokenizer vocabulary contains duplicate tokens.")
        if unk_token not in tokens:
            raise ValueError(f"unk_token {unk_token!r} must be present in tokens.")

        self._tokens: tuple[str, ...] = tuple(tokens)
        self._unk_token: str = unk_token
        self._stoi: dict[str, int] = {tok: i for i, tok in enumerate(self._tokens)}
        self._itos: dict[int, str] = dict(enumerate(self._tokens))
        self._unk_id: int = self._stoi[unk_token]

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @property
    def unk_id(self) -> int:
        return self._unk_id

    @classmethod
    def from_text(cls, text: str, unk_token: str = UNK_TOKEN) -> CharTokenizer:
        if not text:
            raise ValueError("Cannot build tokenizer from empty text.")
        unique_chars = sorted(ch for ch in set(text) if ch != unk_token)
        return cls(tokens=[unk_token, *unique_chars], unk_token=unk_token)

    def encode(self, text: str, *, strict: bool = False) -> list[int]:
        """Convert text into token IDs.

        Args:
            text: Input string to tokenize.
            strict: If True, raise ValueError on unseen characters.
                    If False, map unseen characters to unk_id.
        """
        if strict:
            unknown = sorted({ch for ch in text if ch not in self._stoi})
            if unknown:
                raise ValueError(f"Unknown character(s) encountered: {unknown!r}")
            return [self._stoi[ch] for ch in text]

        return [self._stoi.get(ch, self._unk_id) for ch in text]

    def decode(self, token_ids: Sequence[int]) -> str:
        """Convert a sequence of token IDs back into a string."""
        chars: list[str] = []
        for idx in token_ids:
            if idx not in self._itos:
                raise ValueError(
                    f"Token ID {idx} out of bounds for vocab_size={self.vocab_size}."
                )
            chars.append(self._itos[idx])
        return "".join(chars)

    def save(self, path: Path) -> None:
        """Atomically serialize tokenizer metadata and vocabulary to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "unk_token": self._unk_token,
            "tokens": list(self._tokens),
        }

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as tmp_file:
                json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
                tmp_path = Path(tmp_file.name)
            tmp_path.replace(path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> CharTokenizer:
        """Load and validate a serialized tokenizer from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        version = data.get("schema_version")
        if version != cls.SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported tokenizer schema_version={version!r}; "
                f"expected {cls.SCHEMA_VERSION}."
            )
        return cls(tokens=data["tokens"], unk_token=data["unk_token"])


class TextDataset:
    """In-memory train/val token buffer serving vectorized (x, y) next-token batches."""

    def __init__(
        self,
        text: str,
        tokenizer: CharTokenizer,
        train_split: float = 0.9,
    ) -> None:
        if not (0.0 < train_split < 1.0):
            raise ValueError(f"train_split must be in (0.0, 1.0), got {train_split}.")

        token_ids = tokenizer.encode(text, strict=False)
        if len(token_ids) < 2:
            raise ValueError("Encoded dataset must contain at least 2 tokens.")

        all_ids = torch.tensor(token_ids, dtype=torch.long)
        split_idx = int(len(all_ids) * train_split)

        self.tokenizer = tokenizer
        self.train_data: torch.Tensor = all_ids[:split_idx]
        self.val_data: torch.Tensor = all_ids[split_idx:]

        if len(self.train_data) == 0 or len(self.val_data) == 0:
            raise ValueError(
                f"Invalid split sizes: train={len(self.train_data)}, val={len(self.val_data)}."
            )

    def _get_split_tensor(self, split: Split) -> torch.Tensor:
        if split == "train":
            return self.train_data
        if split == "val":
            return self.val_data
        raise ValueError(f"Invalid split {split!r}. Expected 'train' or 'val'.")

    def get_batch(
        self,
        split: Split,
        batch_size: int,
        block_size: int,
        device: str | torch.device = "cpu",
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a batch of (input_ids, targets) tensors of shape [batch_size, block_size]."""
        if batch_size <= 0 or block_size <= 0:
            raise ValueError(
                f"batch_size ({batch_size}) and block_size ({block_size}) must be positive."
            )

        data = self._get_split_tensor(split)
        max_start = len(data) - block_size
        if max_start <= 0:
            raise ValueError(
                f"Split {split!r} has {len(data)} tokens, which is too short "
                f"for block_size={block_size} (need at least {block_size + 1})."
            )

        # Vectorized 2D gather avoids Python loops and tensor stacking overhead.
        starts = torch.randint(0, max_start, (batch_size,), generator=generator)
        offsets = torch.arange(block_size, dtype=torch.long)
        indices = starts.unsqueeze(1) + offsets.unsqueeze(0)  # [B, T]

        x = data[indices]
        y = data[indices + 1]
        return (
            x.to(device=device, non_blocking=True),
            y.to(device=device, non_blocking=True),
        )


def _run_offline_unit_tests() -> None:
    """Fast, deterministic tests that require no network access."""
    synthetic_text = ("The quick brown fox jumps over the lazy dog.\n") * 20
    tok = CharTokenizer.from_text(synthetic_text)

    # 1. Exact round-trip on in-vocabulary text
    sample = "The quick brown fox"
    assert tok.decode(tok.encode(sample, strict=True)) == sample

    # 2. Unknown character policy (strict vs graceful fallback)
    assert tok.unk_id in tok.encode("hello @world!", strict=False)
    try:
        tok.encode("hello @world!", strict=True)
        raise AssertionError("Expected ValueError for unseen character in strict mode.")
    except ValueError:
        pass

    # 3. Out-of-bounds decode guard
    try:
        tok.decode([tok.vocab_size])
        raise AssertionError("Expected ValueError for out-of-bounds token ID.")
    except ValueError:
        pass

    # 4. Atomic save/load round-trip inside an isolated temp directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        tok_path = Path(tmp_dir) / "tokenizer.json"
        tok.save(tok_path)
        reloaded = CharTokenizer.load(tok_path)
        assert reloaded.vocab_size == tok.vocab_size
        assert reloaded.encode(sample) == tok.encode(sample)

    # 5. Dataset batch shapes, bounds, shift invariant, and reproducibility
    ds = TextDataset(synthetic_text, tok, train_split=0.8)
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    x1, y1 = ds.get_batch("train", batch_size=8, block_size=16, generator=g1)
    x2, y2 = ds.get_batch("train", batch_size=8, block_size=16, generator=g2)

    assert x1.shape == (8, 16) and y1.shape == (8, 16)
    assert x1.dtype == torch.long and y1.dtype == torch.long
    assert torch.equal(x1, x2) and torch.equal(y1, y2), "Generator seed was not deterministic."
    assert torch.equal(x1[:, 1:], y1[:, :-1]), "Targets y must equal x shifted by 1."
    assert 0 <= x1.min().item() and x1.max().item() < tok.vocab_size
    assert 0 <= y1.min().item() and y1.max().item() < tok.vocab_size

    # 6. Validation split works & invalid split name fails loudly
    xv, yv = ds.get_batch("val", batch_size=4, block_size=16)
    assert xv.shape == (4, 16) and yv.shape == (4, 16)
    try:
        ds.get_batch("trani", batch_size=4, block_size=16)  # type: ignore[arg-type]
        raise AssertionError("Expected ValueError on typo in split name.")
    except ValueError:
        pass

    # 7. Short-split boundary error check
    try:
        ds.get_batch("val", batch_size=4, block_size=len(ds.val_data))
        raise AssertionError("Expected ValueError when block_size >= split length.")
    except ValueError:
        pass


def _run_integration_smoke_test() -> None:
    """Verify full pipeline with the real dataset and shared Config contract."""
    cfg = Config()
    text = load_text()
    tokenizer = CharTokenizer.from_text(text)
    dataset = TextDataset(text, tokenizer)

    gen = torch.Generator().manual_seed(cfg.seed)
    x, y = dataset.get_batch("train", cfg.batch_size, cfg.block_size, generator=gen)

    assert x.shape == (cfg.batch_size, cfg.block_size)
    assert y.shape == (cfg.batch_size, cfg.block_size)
    assert torch.equal(x[:, 1:], y[:, :-1])

    logger.info(
        "data.py OK | chars=%s | vocab_size=%d (includes %s) | train=%s | val=%s",
        f"{len(text):,}",
        tokenizer.vocab_size,
        tokenizer.UNK_TOKEN,
        f"{len(dataset.train_data):,}",
        f"{len(dataset.val_data):,}",
    )
    logger.info("Sample x[:25] -> %r", tokenizer.decode(x[0, :25].tolist()))
    logger.info("Sample y[:25] -> %r", tokenizer.decode(y[0, :25].tolist()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    _run_offline_unit_tests()
    logger.info("Offline unit tests passed (7/7).")
    _run_integration_smoke_test() 