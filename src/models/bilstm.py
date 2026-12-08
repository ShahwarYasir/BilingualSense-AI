"""BiLSTM sentiment classifier + the vocabulary/tokenizer it needs.

Shared by training (src/training/bilstm.py) and inference (BiLSTMPredictor), so the
tokenisation at serving time is exactly the tokenisation used in training.

Input text is expected to be ALREADY normalised with src.preprocessing.clean.normalize_text
(the `norm` column in data/processed/*.csv; the predictor normalises raw text itself).
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

N_CLASSES = 3
PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1

# <url>/<user> are placeholders produced by normalize_text; keep them as single tokens.
# Words (incl. Roman Urdu) = \w+ runs; every other non-space char (! ? emoji) is its own token.
_TOKEN = re.compile(r"<url>|<user>|\w+|[^\w\s]")


def tokenize(norm_text):
    return _TOKEN.findall(norm_text)


class Vocab:
    """Token <-> id mapping. Fit on TRAIN text only."""

    def __init__(self, itos, max_len):
        self.itos, self.max_len = list(itos), int(max_len)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, train_texts, max_len, min_freq=2, max_size=50_000):
        counts = Counter(tok for t in train_texts for tok in tokenize(t))
        kept = [t for t, c in counts.most_common(max_size) if c >= min_freq]
        return cls([PAD, UNK] + kept, max_len)

    def __len__(self):
        return len(self.itos)

    def encode(self, norm_text):
        """-> (list of ids truncated to max_len, true length >= 1)."""
        ids = [self.stoi.get(t, UNK_ID) for t in tokenize(norm_text)][: self.max_len]
        if not ids:                      # e.g. text that normalises to nothing tokenisable
            ids = [UNK_ID]
        return ids, len(ids)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"max_len": self.max_len, "itos": self.itos}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["itos"], d["max_len"])

    def fingerprint(self):
        """Stable fingerprint of vocabulary order and sequence length for checkpoint pairing."""
        payload = json.dumps(
            {"max_len": self.max_len, "itos": self.itos},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class BiLSTMClassifier(nn.Module):
    """Embedding -> BiLSTM -> [masked max-pool ; masked mean-pool] -> dropout -> Linear -> ReLU -> dropout -> Linear(3)."""

    def __init__(self, vocab_size, embed_dim=128, hidden=128, dropout=0.3, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embed_dim, hidden, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(4 * hidden, hidden)          # 2 directions x (max + mean)
        self.fc2 = nn.Linear(hidden, N_CLASSES)

    def forward(self, ids, lengths):
        """ids: (B, T) long, lengths: (B,) long on CPU or same device (true lengths, all >= 1)."""
        x = self.drop(self.embed(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))   # (B, T, 2H)
        mask = (torch.arange(ids.size(1), device=ids.device)[None, :] < lengths.to(ids.device)[:, None]).unsqueeze(-1)
        mx = out.masked_fill(~mask, float("-inf")).max(dim=1).values
        mean = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        h = self.drop(torch.cat([mx, mean], dim=1))
        return self.fc2(self.drop(torch.relu(self.fc1(h))))
