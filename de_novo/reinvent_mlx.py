from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
import numpy as np

_REINVENT_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


class ReinventTokenizer:
    """Exact tokenizer matching AstraZeneca's pretrained REINVENT4 vocabulary."""

    def __init__(
        self,
        tokens: list[str],
        bos_token: str = "^",
        eos_token: str = "$",
    ) -> None:
        self.tokens = list(tokens)
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        self.bos_token = bos_token
        self.eos_token = eos_token
        if bos_token not in self.token_to_id or eos_token not in self.token_to_id:
            raise ValueError(
                f"Vocabulary missing BOS ({bos_token!r}) or EOS ({eos_token!r}): "
                f"{self.tokens[:10]}"
            )
        self.bos_id = self.token_to_id[bos_token]
        self.eos_id = self.token_to_id[eos_token]
        # Build regex prioritizing longer vocabulary tokens first (e.g. [nH], Cl, Br, %10).
        escaped = sorted(
            (re.escape(t) for t in self.tokens if t not in {bos_token, eos_token}),
            key=len,
            reverse=True,
        )
        self._vocab_re = re.compile("|".join(escaped)) if escaped else _REINVENT_REGEX

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def tokenize(self, smiles: str) -> list[str]:
        toks = self._vocab_re.findall(smiles)
        if "".join(toks) != smiles:
            # Fallback to generic SMILES regex to produce an informative error
            alt = _REINVENT_REGEX.findall(smiles)
            missing = [t for t in alt if t not in self.token_to_id]
            raise ValueError(
                f"Cannot tokenize SMILES {smiles!r} with REINVENT4 vocab; missing={missing}"
            )
        return toks

    def encode(self, smiles: str) -> list[int]:
        toks = self.tokenize(smiles)
        return [self.bos_id] + [self.token_to_id[t] for t in toks] + [self.eos_id]

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for idx in ids:
            if idx == self.bos_id:
                continue
            if idx == self.eos_id:
                break
            if 0 <= idx < len(self.tokens):
                out.append(self.tokens[idx])
        return "".join(out)

    def pad_batch(self, seqs: list[list[int]]) -> tuple[mx.array, mx.array]:
        """Pad sequences with eos_id and return (tokens, target_loss_mask)."""
        max_len = max(len(s) for s in seqs)
        arr = np.full((len(seqs), max_len), self.eos_id, dtype=np.int32)
        mask = np.zeros((len(seqs), max_len - 1), dtype=np.float32)
        for i, seq in enumerate(seqs):
            arr[i, : len(seq)] = seq
            # Include predictions for seq[1:] (through the terminating EOS token).
            mask[i, : len(seq) - 1] = 1.0
        return mx.array(arr, dtype=mx.int32), mx.array(mask, dtype=mx.float32)


class ReinventPrior(nn.Module):
    """Native MLX mirror of REINVENT4's pretrained LSTM/GRU SMILES generator."""

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 256,
        layer_size: int = 512,
        num_layers: int = 3,
        cell_type: str = "lstm",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.layer_size = layer_size
        self.num_layers = num_layers
        self.cell_type = cell_type.lower()

        self.embedding = nn.Embedding(vocab_size, embedding_size)
        if self.cell_type == "lstm":
            self.rnns = [
                nn.LSTM(embedding_size if i == 0 else layer_size, layer_size)
                for i in range(num_layers)
            ]
        elif self.cell_type == "gru":
            self.rnns = [
                nn.GRU(embedding_size if i == 0 else layer_size, layer_size)
                for i in range(num_layers)
            ]
        else:
            raise ValueError(f"Unsupported REINVENT4 cell_type: {cell_type!r}")
        self.linear = nn.Linear(layer_size, vocab_size)

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.embedding(tokens)
        if self.cell_type == "lstm":
            for rnn in self.rnns:
                x, _ = rnn(x)
        else:
            for rnn in self.rnns:
                x = rnn(x)
        return self.linear(x)

    def sequence_nll(self, tokens: mx.array, loss_mask: mx.array) -> mx.array:
        """Return total NLL per sequence, shape (B,), matching REINVENT4 likelihood."""
        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]
        logits = self(inp)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        return mx.sum(ce * loss_mask, axis=-1)

    def sample(
        self,
        batch_size: int,
        tokenizer: ReinventTokenizer,
        max_len: int = 128,
        temperature: float = 1.0,
    ) -> tuple[mx.array, mx.array]:
        """Stateful autoregressive sampling returning (token_ids, seq_nlls)."""
        self.eval()
        cur_tok = mx.full((batch_size, 1), tokenizer.bos_id, dtype=mx.int32)
        hidden_states: list[mx.array | None] = [None] * self.num_layers
        cell_states: list[mx.array | None] = [None] * self.num_layers

        all_tokens: list[np.ndarray] = [
            np.full(batch_size, tokenizer.bos_id, dtype=np.int32)
        ]
        nlls = np.zeros(batch_size, dtype=np.float32)
        finished = np.zeros(batch_size, dtype=bool)
        temp = max(1e-5, float(temperature))

        for _ in range(max_len):
            x = self.embedding(cur_tok)
            if self.cell_type == "lstm":
                for i, rnn in enumerate(self.rnns):
                    h_seq, c_seq = rnn(x, hidden=hidden_states[i], cell=cell_states[i])
                    hidden_states[i] = h_seq[:, 0, :]
                    cell_states[i] = c_seq[:, 0, :]
                    x = h_seq
            else:
                for i, rnn in enumerate(self.rnns):
                    h_seq = rnn(x, hidden=hidden_states[i])
                    hidden_states[i] = h_seq[:, 0, :]
                    x = h_seq

            logits = self.linear(x)[:, 0, :] / temp
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            next_tok = mx.random.categorical(logits).astype(mx.int32)
            mx.eval(next_tok, log_probs)

            nt_np = np.array(next_tok, dtype=np.int32)
            lp_np = np.array(log_probs, dtype=np.float32)
            active = ~finished
            nlls[active] -= lp_np[active, nt_np[active]]
            nt_np[finished] = tokenizer.eos_id
            all_tokens.append(nt_np)
            finished |= nt_np == tokenizer.eos_id
            if finished.all():
                break
            cur_tok = mx.array(nt_np[:, None], dtype=mx.int32)

        tok_matrix = np.stack(all_tokens, axis=1)
        return mx.array(tok_matrix, dtype=mx.int32), mx.array(nlls, dtype=mx.float32)

    @classmethod
    def from_pretrained(
        cls,
        weights_path: Path,
        config_path: Path,
    ) -> tuple[ReinventPrior, ReinventTokenizer]:
        cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        net = cfg["network_params"]
        tokenizer = ReinventTokenizer(
            tokens=cfg["vocabulary_tokens"],
            bos_token=cfg.get("bos_token", "^"),
            eos_token=cfg.get("eos_token", "$"),
        )
        model = cls(
            vocab_size=tokenizer.vocab_size,
            embedding_size=int(net["embedding_layer_size"]),
            layer_size=int(net["layer_size"]),
            num_layers=int(net["num_layers"]),
            cell_type=str(net.get("cell_type", "lstm")),
        )
        model.load_weights(str(weights_path), strict=True)
        model.eval()
        return model, tokenizer
