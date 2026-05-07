import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
import base64

def get_base64_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg = get_base64_image("bg.jpeg")

nltk.download('stopwords', quiet=True)

model      = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
stop_words = set(stopwords.words('english'))
stemmer    = PorterStemmer()

def clean_text(text):
    text  = re.sub(r'<.*?>', '', text)
    text  = re.sub(r'[^a-zA-Z\s]', '', text)
    text  = text.lower()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [stemmer.stem(w) for w in words]
    return ' '.join(words)

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="centered")

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}

    html {{
        background-image: url('data:image/png;base64,{bg}') !important;
        background-size: cover !important;
        background-position: center !important;
        background-attachment: fixed !important;
    }}

    body {{
        background: transparent !important;
    }}

    #root, .stApp, .main, .block-container,
    [data-testid="stAppViewContainer"],
    [data-testid="stApp"],
    [class*="appview"],
    [class*="stApp"] {{
        background: transparent !important;
    }}

    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {{
        background: transparent !important;
    }}

    html::before {{
        content: '';
        position: fixed;
        inset: 0;
        background: rgba(0, 0, 0, 0.72);
        z-index: 0;
        pointer-events: none;
    }}

    .block-container {{
        position: relative;
        z-index: 1;
        padding-top: 0 !important;
        max-width: 680px;
    }}
    .hero {{
        text-align: center;
        padding: 3rem 1rem 2rem;
    }}
    .hero-badge {{
        display: inline-block;
        background: #1a1a2e;
        color: #818cf8;
        border: 1px solid #312e81;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 500;
        padding: 4px 14px;
        margin-bottom: 1.2rem;
        letter-spacing: 0.05em;
    }}
    .hero h1 {{
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #fff 0%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.75rem;
        line-height: 1.15;
    }}
    .hero p {{
        color: #9ca3af;
        font-size: 1rem;
        margin: 0;
    }}
    .card {{
        background: rgba(22, 22, 22, 0.75) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.07) !important;
        border-radius: 16px;
        padding: 1.75rem;
        margin-bottom: 1rem;
    }}
    .stTextArea textarea {{
        background: rgba(26,26,26,0.8) !important;
        border: 1px solid #2a2a2a !important;
        border-radius: 12px !important;
        color: #e5e7eb !important;
        font-size: 15px !important;
        font-family: 'Inter', sans-serif !important;
        padding: 14px !important;
        resize: none !important;
    }}
    .stTextArea textarea:focus {{
        border-color: #4f46e5 !important;
        box-shadow: 0 0 0 3px rgba(79,70,229,0.15) !important;
    }}
    .stTextArea textarea::placeholder {{ color: #4b5563 !important; }}
    .stButton > button {{
        width: 100%;
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.5rem !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.01em;
        transition: opacity 0.2s;
    }}
    .stButton > button:hover {{ opacity: 0.88 !important; }}
    .result-positive {{
        background: rgba(5, 46, 22, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid #065f46;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin: 1rem 0;
    }}
    .result-negative {{
        background: rgba(28, 10, 10, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid #7f1d1d;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin: 1rem 0;
    }}
    .result-neutral {{
        background: rgba(26, 26, 46, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid #312e81;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin: 1rem 0;
    }}
    .result-label {{
        font-size: 13px;
        font-weight: 500;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin: 0 0 6px;
    }}
    .result-sentiment {{
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 4px;
    }}
    .result-conf {{
        font-size: 13px;
        margin: 0;
    }}
    .bar-wrap {{
        background: rgba(31,31,31,0.8);
        border-radius: 999px;
        height: 8px;
        margin: 6px 0 16px;
        overflow: hidden;
    }}
    .bar-fill-pos {{ height: 100%; border-radius: 999px; background: #10b981; }}
    .bar-fill-neg {{ height: 100%; border-radius: 999px; background: #ef4444; }}
    .bar-fill-neu {{ height: 100%; border-radius: 999px; background: #818cf8; }}
    .prob-row {{
        display: flex;
        justify-content: space-between;
        font-size: 13px;
        color: #9ca3af;
        margin-bottom: 2px;
    }}
    .prob-val {{ font-weight: 600; color: #e5e7eb; }}
    .stat-row {{
        display: flex;
        gap: 10px;
        margin-top: 1rem;
    }}
    .stat-box {{
        flex: 1;
        background: rgba(26,26,26,0.6) !important;
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        text-align: center;
    }}
    .stat-val {{ font-size: 20px; font-weight: 700; color: #e5e7eb; margin: 0 0 2px; }}
    .stat-lbl {{ font-size: 11px; color: #6b7280; margin: 0; }}
    .examples-row {{
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        margin-top: 0.5rem;
    }}
    .example-chip {{
        background: rgba(31,31,31,0.8);
        border: 1px solid #2a2a2a;
        border-radius: 999px;
        padding: 5px 13px;
        font-size: 12px;
        color: #9ca3af;
    }}
    footer {{ display: none !important; }}
    #MainMenu {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="hero">
    <div class="hero-badge">ML-powered · 88.87% accuracy</div>
    <h1>Sentiment Analyzer</h1>
    <p>Paste any movie or product review and get an instant sentiment prediction.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

user_input = st.text_area(
    "Your review",
    height=140,
    placeholder="e.g. The movie had stunning visuals but the plot was disappointing...",
    label_visibility="collapsed"
)

st.markdown("""
<p style="font-size:12px;color:#4b5563;margin:6px 0 8px;">Try an example:</p>
<div class="examples-row">
  <span class="example-chip">Amazing film, loved it</span>
  <span class="example-chip">Complete waste of time</span>
  <span class="example-chip">It was just okay</span>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

analyze = st.button("Analyze sentiment")

if analyze:
    if user_input.strip() == "":
        st.warning("Please enter a review first.")
    else:
        cleaned    = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        confidence = model.predict_proba(vectorized)[0]
        pos_pct    = round(confidence[1] * 100, 1)
        neg_pct    = round(confidence[0] * 100, 1)
        score      = max(pos_pct, neg_pct)
        is_neutral = score < 65

        if is_neutral:
            st.markdown(f"""
            <div class="result-neutral">
                <p class="result-label" style="color:#818cf8;">Result</p>
                <p class="result-sentiment" style="color:#a5b4fc;">Mixed / Neutral</p>
                <p class="result-conf" style="color:#6366f1;">Low confidence — the review has mixed signals</p>
            </div>""", unsafe_allow_html=True)
        elif prediction == 1:
            st.markdown(f"""
            <div class="result-positive">
                <p class="result-label" style="color:#10b981;">Result</p>
                <p class="result-sentiment" style="color:#34d399;">Positive</p>
                <p class="result-conf" style="color:#6ee7b7;">{score}% confidence</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
                <p class="result-label" style="color:#ef4444;">Result</p>
                <p class="result-sentiment" style="color:#f87171;">Negative</p>
                <p class="result-conf" style="color:#fca5a5;">{score}% confidence</p>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div style="margin-top:1rem;">
            <div class="prob-row">
                <span>Positive</span>
                <span class="prob-val">{pos_pct}%</span>
            </div>
            <div class="bar-wrap"><div class="bar-fill-pos" style="width:{pos_pct}%"></div></div>
            <div class="prob-row">
                <span>Negative</span>
                <span class="prob-val">{neg_pct}%</span>
            </div>
            <div class="bar-wrap"><div class="bar-fill-neg" style="width:{neg_pct}%"></div></div>
        </div>
        <div class="stat-row">
            <div class="stat-box">
                <p class="stat-val">88.87%</p>
                <p class="stat-lbl">Model accuracy</p>
            </div>
            <div class="stat-box">
                <p class="stat-val">50K</p>
                <p class="stat-lbl">Training reviews</p>
            </div>
            <div class="stat-box">
                <p class="stat-val">10K</p>
                <p class="stat-lbl">Vocabulary size</p>
            </div>
        </div>
        """, unsafe_allow_html=True)