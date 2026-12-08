import pytest
import torch

from src.models.bilstm import BiLSTMClassifier, Vocab, tokenize
from src.models.predictors import LABELS, BiLSTMPredictor

TEXTS = ["yeh movie bohat achi thi!", "bura bekar kaam", "kal meeting hai", "this is not good"] * 5


def _write_predictor_artifacts(tmp_path, checkpoint_vocab, artifact_vocab=None,
                               labels=None, checkpoint_max_len=None):
    artifact_vocab = artifact_vocab or checkpoint_vocab
    artifact_vocab.save(tmp_path / "vocab.json")
    model = BiLSTMClassifier(len(checkpoint_vocab), 8, 8, 0.1)
    torch.save({"state_dict": model.state_dict(), "labels": labels or LABELS,
                "vocab_size": len(checkpoint_vocab), "embed_dim": 8, "hidden": 8,
                "dropout": 0.1, "max_len": checkpoint_max_len or checkpoint_vocab.max_len,
                "vocab_fingerprint": checkpoint_vocab.fingerprint()}, tmp_path / "b.pt")
    return str(tmp_path / "b.pt"), str(tmp_path / "vocab.json")


def test_tokenize_keeps_placeholders_and_punct():
    assert tokenize("acha hai! <user> <url> :)") == ["acha", "hai", "!", "<user>", "<url>", ":", ")"]


def test_vocab_roundtrip_and_unk(tmp_path):
    v = Vocab.build(TEXTS, max_len=4, min_freq=2)
    v.save(tmp_path / "v.json")
    v2 = Vocab.load(tmp_path / "v.json")
    assert v2.itos == v.itos and v2.max_len == 4
    ids, n = v2.encode("zzzunseen word acha acha acha acha")
    assert n == 4 and len(ids) == 4 and ids[0] == 1          # unseen -> <unk>


def test_vocab_unicode_roundtrip_utf8(tmp_path):
    v = Vocab.build(["māzā acha 😅 café"], max_len=12, min_freq=1)
    path = tmp_path / "unicode_vocab.json"
    v.save(path)
    assert "😅" in path.read_bytes().decode("utf-8")
    v2 = Vocab.load(path)
    assert v2.itos == v.itos and v2.max_len == v.max_len
    assert v2.encode("māzā acha 😅 café") == v.encode("māzā acha 😅 café")


def test_vocab_empty_text_has_length_one():
    v = Vocab.build(TEXTS, max_len=8)
    assert v.encode("")[1] == 1


def test_forward_shape_and_padding_invariance():
    torch.manual_seed(0)
    m = BiLSTMClassifier(50, 8, 8, 0.0).eval()
    a = torch.tensor([[5, 6, 7, 0, 0]]); b = torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        oa, ob = m(a, torch.tensor([3])), m(b, torch.tensor([3]))
    assert oa.shape == (1, 3) and torch.allclose(oa, ob, atol=1e-5)   # padding must not change the output


@pytest.fixture
def predictor(tmp_path):
    v = Vocab.build(TEXTS, max_len=16, min_freq=1)
    ckpt, vocab = _write_predictor_artifacts(tmp_path, v)
    return BiLSTMPredictor(ckpt, vocab)


def test_contract_keys_and_probs(predictor):
    r = predictor.predict("Yeh movie BOHAT achi thi!!!")
    assert set(r) >= {"sentiment_label", "sentiment_scores", "model_name", "model_version", "warnings"}
    assert r["sentiment_label"] in LABELS and abs(sum(r["sentiment_scores"].values()) - 1) < 1e-6
    assert r["model_name"] == "bilstm"


def test_predictor_rejects_different_vocabulary_token_order(tmp_path):
    v = Vocab.build(TEXTS, max_len=16, min_freq=1)
    reordered = Vocab(v.itos[:2] + list(reversed(v.itos[2:])), v.max_len)
    ckpt, vocab = _write_predictor_artifacts(tmp_path, v, artifact_vocab=reordered)
    with pytest.raises(ValueError, match="token order"):
        BiLSTMPredictor(ckpt, vocab)


def test_predictor_rejects_vocabulary_max_len_mismatch(tmp_path):
    v = Vocab.build(TEXTS, max_len=16, min_freq=1)
    mismatched = Vocab(v.itos, v.max_len - 1)
    ckpt, vocab = _write_predictor_artifacts(tmp_path, v, artifact_vocab=mismatched)
    with pytest.raises(ValueError, match="max_len"):
        BiLSTMPredictor(ckpt, vocab)


def test_predictor_rejects_checkpoint_label_order_mismatch(tmp_path):
    v = Vocab.build(TEXTS, max_len=16, min_freq=1)
    ckpt, vocab = _write_predictor_artifacts(
        tmp_path, v, labels=["Positive", "Neutral", "Negative"])
    with pytest.raises(ValueError, match="label order"):
        BiLSTMPredictor(ckpt, vocab)


def test_predictor_rejects_vocabulary_size_mismatch(tmp_path):
    v = Vocab.build(TEXTS, max_len=16, min_freq=1)
    smaller = Vocab(v.itos[:-1], v.max_len)
    ckpt, vocab = _write_predictor_artifacts(tmp_path, v, artifact_vocab=smaller)
    with pytest.raises(ValueError, match="vocabulary size"):
        BiLSTMPredictor(ckpt, vocab)


def test_empty_and_urdu_script(predictor):
    for bad in ["", "   ", None]:
        with pytest.raises(ValueError):
            predictor.predict(bad)
    assert predictor.predict("یہ اچھا ہے")["warnings"]
