import pytest
import torch

from src.models.bilstm import BiLSTMClassifier, Vocab, tokenize
from src.models.predictors import LABELS, BiLSTMPredictor

TEXTS = ["yeh movie bohat achi thi!", "bura bekar kaam", "kal meeting hai", "this is not good"] * 5


def test_tokenize_keeps_placeholders_and_punct():
    assert tokenize("acha hai! <user> <url> :)") == ["acha", "hai", "!", "<user>", "<url>", ":", ")"]


def test_vocab_roundtrip_and_unk(tmp_path):
    v = Vocab.build(TEXTS, max_len=4, min_freq=2)
    v.save(tmp_path / "v.json")
    v2 = Vocab.load(tmp_path / "v.json")
    assert v2.itos == v.itos and v2.max_len == 4
    ids, n = v2.encode("zzzunseen word acha acha acha acha")
    assert n == 4 and len(ids) == 4 and ids[0] == 1          # unseen -> <unk>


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
    v.save(tmp_path / "vocab.json")
    m = BiLSTMClassifier(len(v), 8, 8, 0.1)
    torch.save({"state_dict": m.state_dict(), "labels": LABELS, "vocab_size": len(v),
                "embed_dim": 8, "hidden": 8, "dropout": 0.1, "max_len": 16}, tmp_path / "b.pt")
    return BiLSTMPredictor(str(tmp_path / "b.pt"), str(tmp_path / "vocab.json"))


def test_contract_keys_and_probs(predictor):
    r = predictor.predict("Yeh movie BOHAT achi thi!!!")
    assert set(r) >= {"sentiment_label", "sentiment_scores", "model_name", "model_version", "warnings"}
    assert r["sentiment_label"] in LABELS and abs(sum(r["sentiment_scores"].values()) - 1) < 1e-6
    assert r["model_name"] == "bilstm"


def test_empty_and_urdu_script(predictor):
    for bad in ["", "   ", None]:
        with pytest.raises(ValueError):
            predictor.predict(bad)
    assert predictor.predict("یہ اچھا ہے")["warnings"]
