"""Model loading for the app.

Rules:
  * Production NEVER returns mock predictions. A development stub exists only when the environment
    variable BILINGUALSENSE_DEV_STUB=1 is set (local use); it is never enabled by default and the
    UI shows a red banner when it is active.
  * Missing artifacts -> a clear error, never a silent fallback.
  * If an artifact is missing or is an un-pulled Git LFS pointer, it is downloaded from the Hugging Face
    model repo named in BILINGUALSENSE_HF_REPO (env var or Streamlit secret), if one is configured.
"""
import os
import urllib.request
from pathlib import Path

import streamlit as st

from src.models.predictors import LABELS

ROOT = Path(__file__).resolve().parents[2]

# model key -> (display name, constructor name, required artifact files)
MODELS = {
    "bilstm": ("BiLSTM", "BiLSTMPredictor", ["artifacts/bilstm.pt", "artifacts/bilstm_vocab.json"]),
    "ann": ("TF-IDF + ANN (MLP)", "ANNPredictor", ["artifacts/ann_mlp.pt", "artifacts/ann_tfidf.joblib"]),
    "baseline": ("TF-IDF + Logistic Regression", "BaselinePredictor", ["artifacts/baseline_tfidf_logreg.joblib"]),
}


class ArtifactError(RuntimeError):
    """Raised when a model's files are missing/unusable. The message is safe to show to the user."""


def dev_stub_enabled():
    return os.environ.get("BILINGUALSENSE_DEV_STUB") == "1"


def _is_lfs_pointer(path):
    try:
        with open(path, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def _hf_repo():
    repo = os.environ.get("BILINGUALSENSE_HF_REPO")
    if not repo:
        try:
            repo = st.secrets.get("BILINGUALSENSE_HF_REPO")
        except Exception:                      # no secrets file configured
            repo = None
    return repo


def _ensure(rel):
    p = ROOT / rel
    if p.exists() and p.stat().st_size > 0 and not _is_lfs_pointer(p):
        return
    repo = _hf_repo()
    if not repo:
        reason = "is a Git LFS pointer (run `git lfs pull`)" if p.exists() else "was not found"
        raise ArtifactError(f"Model file `{rel}` {reason}, and no Hugging Face repo is configured "
                            f"(BILINGUALSENSE_HF_REPO).")
    url = f"https://huggingface.co/{repo}/resolve/main/{Path(rel).name}"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, p)
    except Exception as e:                     # network/404
        p.unlink(missing_ok=True)
        raise ArtifactError(f"Could not download `{rel}` from {url}: {e}") from e


class DevStubPredictor:
    """LOCAL DEVELOPMENT ONLY. Returns fixed fake scores. Enabled only via BILINGUALSENSE_DEV_STUB=1."""
    name, version = "DEV_STUB_NOT_A_MODEL", "stub"

    def predict(self, text):
        from src.models.predictors import _prepare
        _, warn = _prepare(text)                                # same ValueError/warnings behaviour
        return {"sentiment_label": "Neutral", "sentiment_scores": {"Negative": 0.2, "Neutral": 0.6, "Positive": 0.2},
                "model_name": self.name, "model_version": self.version, "warnings": warn}


@st.cache_resource(show_spinner="Loading model...")
def load_predictor(key):
    """Load a predictor by key. Raises ArtifactError with a user-safe message on failure."""
    _, cls_name, files = MODELS[key]
    for rel in files:
        _ensure(rel)
    import src.models.predictors as P
    try:
        return getattr(P, cls_name)(*[str(ROOT / f) for f in files])
    except Exception as e:
        raise ArtifactError(f"Model files for {MODELS[key][0]} exist but could not be loaded: {e}") from e


def available_models():
    """Keys whose files are present locally or fetchable. Cheap check, does not load models."""
    ok = []
    for k, (_, _, files) in MODELS.items():
        if all((ROOT / f).exists() and not _is_lfs_pointer(ROOT / f) for f in files) or _hf_repo():
            ok.append(k)
    return ok
