"""Next-event LSTM model (DeepLog style): body (embedding + LSTM) and head (linear classifier).

The body/head split is used in federated training: the body is shared and the head can stay at the client
(partial sharing). In centralized training both are trained together.

Two PAD modes:
  masked            PAD never enters the LSTM. padding_idx = 0 in the embedding. When samples with equal
                    context length are given in the same batch they are processed directly without PAD;
                    a mixed batch uses pack_padded_sequence. Both paths give exactly the same result.
  padding_included  PAD is an ordinary symbol with a trainable embedding and enters the LSTM.
"""

from __future__ import annotations

import torch
from torch import nn

from .parsing import PAD_ID
from .protocol import encode_masked, encode_with_padding


class LogLSTM(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 64, hidden_dim: int = 128, num_layers: int = 2,
                 dropout: float = 0.1, mode: str = "masked"):
        super().__init__()
        self.mode = mode
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID if mode == "masked" else None)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, vocab_size)

    # body: learns the temporal dependencies (the shared part)
    def encode(self, x: torch.Tensor, lengths: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """If ``mode`` is given the model encodes with that protocol (for cross evaluation)."""
        if (mode or self.mode) != "masked":
            return encode_with_padding(self.embedding, self.lstm, x)
        k = int(lengths[0])
        if bool((lengths == k).all()):                      # equal lengths: processed directly without PAD
            _, (h_n, _) = self.lstm(self.embedding(x[:, x.shape[1] - k:]))
            return h_n[-1]
        return encode_masked(self.embedding, self.lstm, x, lengths)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        return self.head(self.drop(self.encode(x, lengths, mode)))

    def body_parameters(self):
        return list(self.embedding.parameters()) + list(self.lstm.parameters())

    def head_parameters(self):
        return list(self.head.parameters())

    def parameter_counts(self) -> dict:
        n = lambda ps: sum(p.numel() for p in ps)
        emb, lstm, head = n(self.embedding.parameters()), n(self.lstm.parameters()), n(self.head.parameters())
        return {"embedding": emb, "lstm": lstm, "head": head, "body": emb + lstm, "total": emb + lstm + head}
