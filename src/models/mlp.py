import torch.nn as nn

N_CLASSES = 3


class MLP(nn.Module):
    """Feed-forward ANN on TF-IDF features: d_in -> h -> h/2 -> 3."""

    def __init__(self, d_in, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, N_CLASSES))

    def forward(self, x):
        return self.net(x)
