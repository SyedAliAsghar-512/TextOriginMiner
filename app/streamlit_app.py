"""Human or AI? Text Origin Miner: Streamlit app (DS-311 Data Mining, Group 7).

One pasted text, four tabs:
  1. Detection        - human / AI probability (TF-IDF + logistic regression, models/detector.joblib)
  2. Likely generator - which of the 6 LLMs (TF-IDF + logistic regression, models/attributor.joblib)
  3. Tell-tale words  - the text with the words that pushed towards AI / human highlighted
  4. Style dashboard  - the text's style features next to the median of each source (from our M1 analysis)
"""
import html, re, string, unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Text Origin Miner", page_icon="🔍", layout="wide")
MODELS = Path(__file__).parent / "models"

# ---------- Same cleaning as the training data (copied from the team notebooks) ----------
NAV_LINES = {
    "The New York Times", "Site Navigation", "Site Search Navigation", "Site Mobile Navigation",
    "Slideshow controls", "Recent Episodes", "What's Next", "transcript", "Covid-19Guidance", "Archive",
    "Supported by", "United States", "Credits", "Data", "Nursing Homes", "Vaccines", "Treatments",
    "Global Vaccinations", "Deaths Above Normal", "Colleges and Universities", "Your County’s Risk",
    "Hospitals Near You", "Your Places",
}
PLACEHOLDER_LINE = re.compile(
    r"^\s*(?:by|written by|published|date|author)\b[^\n]{0,30}\[[^\]\n]{1,40}\][^\n]{0,20}$|^\s*by your name\s*$", re.I)


def clean_text(text):
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = re.sub(r"<[^<>\n]{1,50}>", " ", text)                    # HTML tags
    text = re.sub(r"\*\*|__", "", text)                              # markdown bold
    text = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]*", "", text)              # markdown headings
    lines = [l for l in text.split("\n")
             if l.strip() not in NAV_LINES and not PLACEHOLDER_LINE.match(l)]
    text = re.sub(r"^\s*(?:Comments\b|Title:)\s*", "", "\n".join(lines))   # leading "Comments" / "Title:"
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def first_words(text, n=1000):            # the models were trained on the first 1,000 words
    return " ".join(text.split()[:n])


# ---------- Style features (same definitions as the Mining lead's M1 notebook) ----------
WORD = re.compile(r"[A-Za-z']+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
PUNCT = set(string.punctuation)
VOWELS = re.compile(r"[aeiouy]+")


def syllables(word):
    word = word.lower()
    n = len(VOWELS.findall(word))
    if word.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def style_features(text):
    words = WORD.findall(text)
    n_words = len(words)
    sentences = [s for s in SENT_SPLIT.split(text.strip()) if WORD.search(s)]
    n_sent = max(len(sentences), 1)
    first_200 = [w.lower() for w in words[:200]]
    syl = sum(syllables(w) for w in words)
    return {
        "word_count": n_words,
        "avg_sentence_len": n_words / n_sent,
        "ttr_200": len(set(first_200)) / max(len(first_200), 1),
        "punct_per_100_words": 100 * sum(ch in PUNCT for ch in text) / max(n_words, 1),
        # Flesch reading ease = 206.835 - 1.015 (words / sentences) - 84.6 (syllables / words)
        "flesch_reading_ease": 206.835 - 1.015 * n_words / n_sent - 84.6 * syl / max(n_words, 1),
    }


# Medians per source from our M1 analysis (1,500 cleaned training texts per source)
SOURCE_MEDIANS = pd.DataFrame({
    "word_count":          [394.0, 583.5, 340.0, 452.0, 383.0, 376.0, 486.0],
    "avg_sentence_len":    [20.66, 22.33, 21.89, 25.11, 23.27, 22.90, 23.98],
    "ttr_200":             [0.61, 0.64, 0.64, 0.60, 0.60, 0.57, 0.60],
    "punct_per_100_words": [15.42, 15.41, 19.42, 17.78, 15.44, 14.51, 13.61],
    "flesch_reading_ease": [47.27, 27.38, 35.51, 41.64, 38.05, 44.93, 34.04],
}, index=["Human_Story", "GPT-4o", "Gemma-2-9B", "Llama-8B", "Mistral-7B", "Qwen-2-72B", "Yi-Large"])
FEATURE_NAMES = {"word_count": "Words", "avg_sentence_len": "Words per sentence", "ttr_200": "Type-token ratio (200 words)",
                 "punct_per_100_words": "Punctuation per 100 words", "flesch_reading_ease": "Flesch reading ease"}


# ---------- Models ----------
@st.cache_resource
def load_model(name):
    path = MODELS / name
    return joblib.load(path) if path.exists() else None


detector = load_model("detector.joblib")
attributor = load_model("attributor.joblib")

st.title("🔍 Human or AI? Text Origin Miner")
st.caption("DS-311 Data Mining · Group 7 · NBC NUST · research demo")
st.warning("AI-text detectors make mistakes, including on genuine human writing. "
           "This is a course demo: never use it to accuse anyone of using AI.")

if detector is None:
    st.error("models/detector.joblib is missing. Upload it from the Product lead's notebook.")
    st.stop()

vectorizer, classifier = detector[0], detector[-1]
terms = np.array(vectorizer.get_feature_names_out())
weights = classifier.coef_[0]                       # positive -> AI, negative -> human
ai_index = list(classifier.classes_).index(1)

text = st.text_area("Paste a news-style text (at least 50 words):", height=220)
go = st.button("Analyse", type="primary")
if go:
    st.session_state["text"] = text
text = st.session_state.get("text", "")
if not text:
    st.info("Paste a text and press **Analyse**.")
    st.stop()

cleaned = clean_text(text)
n_words = len(cleaned.split())
if n_words < 50:
    st.error(f"Please paste at least 50 words (after cleaning: {n_words}).")
    st.stop()
model_text = first_words(cleaned)

tab_detect, tab_gen, tab_words, tab_style = st.tabs(
    ["Human or AI?", "Likely generator", "Tell-tale words", "Style dashboard"])

# ---------- 1. Detection ----------
with tab_detect:
    p_ai = float(detector.predict_proba([model_text])[0][ai_index])
    st.subheader("Likely AI-generated" if p_ai >= 0.5 else "Likely human-written")
    c1, c2 = st.columns(2)
    c1.metric("Probability of AI", f"{p_ai:.0%}")
    c2.metric("Probability of human", f"{1 - p_ai:.0%}")
    st.progress(p_ai)
    if 0.35 <= p_ai <= 0.65:
        st.info("The model is unsure about this text (probability close to 50%).")
    st.caption(f"{n_words} words after cleaning · TF-IDF word 1–2-grams + logistic regression, trained on the Defactify dataset")

# ---------- 2. Likely generator ----------
with tab_gen:
    if attributor is None:
        st.info("models/attributor.joblib is not uploaded yet (it comes from the Mining lead's notebook).")
    else:
        probs = attributor.predict_proba([model_text])[0]
        gen = pd.DataFrame({"generator": attributor.classes_, "probability": probs}).sort_values("probability", ascending=False)
        top = gen.iloc[0]
        st.subheader(f"If this text is AI-written, it is most like **{top.generator}** ({top.probability:.0%})")
        st.bar_chart(gen.set_index("generator")["probability"], horizontal=True)
        if p_ai < 0.5:
            st.caption("The detector thinks this text is human, so treat this guess with extra care: "
                       "the generator model was trained on AI texts only.")

# ---------- 3. Tell-tale words ----------
with tab_words:
    contribution = vectorizer.transform([model_text]).toarray()[0] * weights
    present = np.nonzero(contribution)[0]
    order = present[np.argsort(contribution[present])]
    to_human = [terms[i] for i in order if contribution[i] < 0][:15]
    to_ai = [terms[i] for i in order[::-1] if contribution[i] > 0][:15]

    ai_words = {w for t in to_ai for w in t.split()}
    human_words = {w for t in to_human for w in t.split()} - ai_words
    pieces = []
    for token in re.split(r"(\w[\w']*)", cleaned[:6000]):
        low = token.lower()
        safe = html.escape(token)
        if low in ai_words:
            pieces.append(f"<mark style='background:#f8c4c4;border-radius:3px'>{safe}</mark>")
        elif low in human_words:
            pieces.append(f"<mark style='background:#c4ecc8;border-radius:3px'>{safe}</mark>")
        else:
            pieces.append(safe)
    st.markdown("<span style='background:#f8c4c4;padding:2px 6px;border-radius:3px'>pushes towards AI</span> &nbsp; "
                "<span style='background:#c4ecc8;padding:2px 6px;border-radius:3px'>pushes towards human</span>",
                unsafe_allow_html=True)
    st.markdown("<div style='line-height:1.8;white-space:pre-wrap'>" + "".join(pieces) + "</div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    left.markdown("**Strongest AI words / phrases**")
    left.write(", ".join(to_ai) or "none")
    right.markdown("**Strongest human words / phrases**")
    right.write(", ".join(to_human) or "none")

# ---------- 4. Style dashboard ----------
with tab_style:
    feats = style_features(cleaned)
    st.subheader("This text vs the typical text of each source")
    cols = st.columns(len(FEATURE_NAMES))
    for col, (key, label) in zip(cols, FEATURE_NAMES.items()):
        human = SOURCE_MEDIANS.loc["Human_Story", key]
        col.metric(label, f"{feats[key]:.2f}" if key == "ttr_200" else f"{feats[key]:.1f}",
                   delta=f"{feats[key] - human:+.2f} vs human median", delta_color="off")
    feature = st.selectbox("Compare one feature", list(FEATURE_NAMES), format_func=FEATURE_NAMES.get)
    chart = SOURCE_MEDIANS[[feature]].rename(columns={feature: "median of source"})
    chart.loc["▶ this text"] = feats[feature]
    st.bar_chart(chart, horizontal=True)
    closest = ((SOURCE_MEDIANS - pd.Series(feats)).abs() / SOURCE_MEDIANS.std()).sum(axis=1).idxmin()
    st.caption(f"By these five style numbers alone, this text is closest to **{closest}**. "
               "Medians come from our M1 analysis of 1,500 cleaned training texts per source.")
