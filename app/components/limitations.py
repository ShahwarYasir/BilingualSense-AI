"""About & limitations page. Only states things that are true of the project as built."""
import streamlit as st


def render():
    st.header("About and limitations")
    st.markdown("""
**What this is.** A university project comparing three text classifiers for three-class sentiment
(Negative / Neutral / Positive): TF-IDF + Logistic Regression, a TF-IDF feed-forward ANN, and a BiLSTM.
The analyzer runs the saved trained models; nothing is mocked.

**Language coverage.** English and Roman Urdu (Urdu written in Latin letters), including mixed messages.
Urdu-script text is **not** supported: the app warns and the result is unreliable.

**Sentiment only.** The models predict sentiment. A *Negative* prediction does **not** mean a person is in crisis, and
this app does not detect crisis, risk or emergencies. No crisis/risk label exists in the data, so no such model was trained.
It is not a diagnostic or safety tool.

**Training data.** The training data is partly labeled by a large language model rather than by humans, so some labels
are noisy. Scores on the human-labeled external set are far lower than on the main test set,
which suggests the models do not transfer as well as the main-test numbers imply.

**Scores are not certainty.** The probabilities shown are raw model outputs, not calibrated. A high percentage can still be wrong.

**Short texts only.** Input is cut at 2,000 characters, and the BiLSTM only reads its first tokens
(a fixed maximum length chosen during training).
""")
