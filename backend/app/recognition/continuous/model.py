"""PyTorch Bidirectional GRU + CTC architecture for continuous ISL recognition."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiGRUCTCModel(nn.Module):
    """Bidirectional GRU encoder followed by framewise linear projection and log-softmax."""

    def __init__(
        self,
        input_dim: int = 228,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 102,
        dropout: float = 0.3,
        use_input_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout = dropout
        self.use_input_norm = use_input_norm

        self.input_norm = nn.LayerNorm(input_dim) if use_input_norm else nn.Identity()
        self.input_dropout = nn.Dropout(0.15 if not use_input_norm else 0.0)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout_layer = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute log probabilities of shape [Batch, Time, NumClasses]."""
        x = self.input_dropout(self.input_norm(x))
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.size(1)
            )
        else:
            out, _ = self.gru(x)
        logits = self.classifier(self.dropout_layer(out))
        return F.log_softmax(logits, dim=-1)
