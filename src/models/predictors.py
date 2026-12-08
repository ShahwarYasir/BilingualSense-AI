"""Inference wrappers for Member 02's app.  Same preprocessing + features as training.

    result = ANNPredictor().predict("yeh movie bohat achi thi")
    -> {sentiment_label, sentiment_scores, model_name, model_version, warnings}
Raises ValueError on empty input (the app should show a friendly message).
"""
import re

import joblib
import numpy as np

from src.preprocessing.clean import normalize_text

LABELS = ["Negative", "Neutral", "Positive"]
URDU = re.compile(r"[\u0600-\u06FF]")
MAX_CHARS = 2000


def _prepare(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter some text.")
    warnings = []
    if URDU.search(text):
        warnings.append("Urdu-script text is not supported by this model; results may be unreliable. "
                        "Please use Roman Urdu or English.")
    norm = normalize_text(text[:MAX_CHARS])
    if not norm:
        raise ValueError("Please enter some text.")
    return norm, warnings


def _result(probs, name, version, warnings):
    probs = np.asarray(probs, dtype=float)
    return {"sentiment_label": LABELS[int(probs.argmax())],
            "sentiment_scores": {l: float(p) for l, p in zip(LABELS, probs)},
            "model_name": name, "model_version": version, "warnings": warnings}


class BaselinePredictor:
    name = "tfidf_logreg"

    def __init__(self, path="artifacts/baseline_tfidf_logreg.joblib", version="v1"):
        b = joblib.load(path)
        self.vec, self.clf, self.version = b["vectorizer"], b["model"], version
        assert list(self.clf.classes_) == LABELS, "label order mismatch"

    def predict(self, text):
        norm, warn = _prepare(text)
        probs = self.clf.predict_proba(self.vec.transform([norm]))[0]
        return _result(probs, self.name, self.version, warn)


class ANNPredictor:
    name = "tfidf_mlp"

    def __init__(self, ckpt="artifacts/ann_mlp.pt", vec="artifacts/ann_tfidf.joblib", version="v1"):
        import torch
        from src.models.mlp import MLP
        self.torch, self.version = torch, version
        ck = torch.load(ckpt, map_location="cpu")
        assert ck["labels"] == LABELS, "label order mismatch"
        self.vec = joblib.load(vec)
        self.net = MLP(ck["input_dim"], ck["config"]["hidden"], ck["config"]["dropout"])
        self.net.load_state_dict(ck["state_dict"]); self.net.eval()

    def predict(self, text):
        norm, warn = _prepare(text)
        x = self.torch.from_numpy(self.vec.transform([norm]).toarray()).float()
        with self.torch.no_grad():
            probs = self.torch.softmax(self.net(x), dim=1)[0].numpy()
        return _result(probs, self.name, self.version, warn)


class BiLSTMPredictor:
    """Inference wrapper for the trained BiLSTM and its matching vocabulary."""
    name = "bilstm"

    def __init__(self, ckpt="artifacts/bilstm.pt", vocab="artifacts/bilstm_vocab.json", version="v1"):
        import torch
        from src.models.bilstm import BiLSTMClassifier, Vocab

        self.torch, self.version = torch, version
        ck = torch.load(ckpt, map_location="cpu")
        required = {"state_dict", "labels", "vocab_size", "embed_dim", "hidden", "dropout",
                    "max_len", "vocab_fingerprint"}
        missing = sorted(required - set(ck))
        if missing:
            raise ValueError(
                "BiLSTM checkpoint is missing compatibility metadata "
                f"{missing}; retrain/export the checkpoint and vocabulary together."
            )
        if ck["labels"] != LABELS:
            raise ValueError(
                f"BiLSTM checkpoint label order {ck['labels']!r} does not match {LABELS!r}; "
                "use a matching checkpoint or retrain the model."
            )
        try:
            self.vocab = Vocab.load(vocab)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"Could not read the BiLSTM vocabulary at {vocab!r}: {exc}") from exc
        if len(self.vocab) != ck["vocab_size"]:
            raise ValueError(
                f"BiLSTM vocabulary size {len(self.vocab)} does not match checkpoint size "
                f"{ck['vocab_size']}; use the matching vocabulary artifact."
            )
        if self.vocab.max_len != ck["max_len"]:
            raise ValueError(
                f"BiLSTM vocabulary max_len {self.vocab.max_len} does not match checkpoint "
                f"max_len {ck['max_len']}; use the matching vocabulary artifact."
            )
        if self.vocab.fingerprint() != ck["vocab_fingerprint"]:
            raise ValueError(
                "BiLSTM vocabulary token order does not match the checkpoint fingerprint; "
                "use the vocabulary artifact exported with this checkpoint."
            )
        self.net = BiLSTMClassifier(ck["vocab_size"], ck["embed_dim"], ck["hidden"], ck["dropout"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()

    def predict(self, text):
        norm, warn = _prepare(text)
        ids, n = self.vocab.encode(norm)
        x = self.torch.tensor([ids], dtype=self.torch.long)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.net(x, self.torch.tensor([n])), dim=1)[0].numpy()
        return _result(probs, self.name, self.version, warn)
