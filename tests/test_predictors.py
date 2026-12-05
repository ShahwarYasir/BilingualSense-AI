import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.models.predictors import LABELS, BaselinePredictor
from src.preprocessing.clean import normalize_text


@pytest.fixture
def baseline(tmp_path):
    texts = ["bahut acha hai", "bura bekar", "kal meeting hai"] * 20
    labels = ["Positive", "Negative", "Neutral"] * 20
    vec = TfidfVectorizer().fit([normalize_text(t) for t in texts])
    clf = LogisticRegression(max_iter=200).fit(vec.transform([normalize_text(t) for t in texts]), labels)
    p = tmp_path / "b.joblib"
    joblib.dump({"vectorizer": vec, "model": clf, "config": {}}, p)
    return BaselinePredictor(str(p))


def test_contract_keys_and_probs(baseline):
    r = baseline.predict("Bahut ACHA hai!!!")
    assert set(r) >= {"sentiment_label", "sentiment_scores", "model_name", "model_version"}
    assert r["sentiment_label"] in LABELS and abs(sum(r["sentiment_scores"].values()) - 1) < 1e-6


def test_empty_and_urdu_script(baseline):
    for bad in ["", "   ", None]:
        with pytest.raises(ValueError):
            baseline.predict(bad)
    assert baseline.predict("یہ اچھا ہے")["warnings"]
