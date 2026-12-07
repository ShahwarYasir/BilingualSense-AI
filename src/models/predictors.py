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
    name = "bilstm"

    def __init__(self, ckpt="artifacts/bilstm.pt", vocab="artifacts/bilstm_vocab.json", version="v1"):
        import torch
        from src.models.bilstm import BiLSTMClassifier, Vocab
        self.torch, self.version = torch, version
        ck = torch.load(ckpt, map_location="cpu")
        assert ck["labels"] == LABELS, "label order mismatch"
        self.vocab = Vocab.load(vocab)
        assert len(self.vocab) == ck["vocab_size"], "vocab does not match checkpoint"
        self.net = BiLSTMClassifier(ck["vocab_size"], ck["embed_dim"], ck["hidden"], ck["dropout"])
        self.net.load_state_dict(ck["state_dict"]); self.net.eval()

    def predict(self, text):
        norm, warn = _prepare(text)                 # same normalize_text as training
        ids, n = self.vocab.encode(norm)
        x = self.torch.tensor([ids], dtype=self.torch.long)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.net(x, self.torch.tensor([n])), dim=1)[0].numpy()
        return _result(probs, self.name, self.version, warn)
