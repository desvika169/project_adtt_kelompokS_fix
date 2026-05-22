import streamlit as st
import pandas as pd
import numpy as np
import re
import time
import json
from datetime import datetime
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard Analisis Sentimen BUMI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #0f1117; }
    
    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e2130 0%, #252a40 100%);
        border: 1px solid #2e3250;
        border-radius: 12px;
        padding: 16px 20px;
    }
    [data-testid="metric-container"] label {
        color: #8892b0 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #ccd6f6 !important;
        font-size: 1.8rem !important;
        font-weight: 700;
    }
    [data-testid="stMetricDelta"] { font-size: 0.75rem !important; }
    
    /* Section headers */
    .section-header {
        color: #64ffda;
        font-size: 1.1rem;
        font-weight: 600;
        border-left: 4px solid #64ffda;
        padding-left: 10px;
        margin: 24px 0 16px 0;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0a0d1a;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1e2130;
        border-radius: 8px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #8892b0 !important;
        border-radius: 6px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #252a40 !important;
        color: #64ffda !important;
    }
    
    /* Upload zone */
    [data-testid="stFileUploader"] {
        border: 2px dashed #2e3250;
        border-radius: 12px;
        padding: 12px;
    }
    
    /* Dataframe */
    .stDataFrame { border-radius: 10px; overflow: hidden; }
    
    /* Divider */
    hr { border-color: #2e3250 !important; }
    
    /* Button */
    .stButton>button {
        background: linear-gradient(135deg, #233554 0%, #1e2130 100%);
        color: #64ffda;
        border: 1px solid #64ffda;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton>button:hover {
        background: #64ffda;
        color: #0a0d1a;
    }
    
    /* Info / warning boxes */
    .stAlert { border-radius: 10px; }
    
    /* Hide hamburger */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPERS & PREPROCESSING
# ─────────────────────────────────────────────

SLANG_DICT = {
    "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "tdk": "tidak", "g": "tidak", "nggk": "tidak",
    "kerass": "keras", "holdd": "hold", "avg": "average", "giniin": "seperti",
}

STOPWORDS_CUSTOM = set([
    "dan","di","ke","dari","yang","untuk","ini","itu","aja","sih","nya","bukan",
    "udah","sudah","saya","aku","yg","karena","dengan","dalam","ada","jadi","buat",
    "pada","juga","kalo","ny","lah","si","bgt","kalau","sama","masih","lagi","moga",
    "semoga","bisa","bikin","krn","yah","bikinan","cuma","cuman","saja","loh","kok",
    "tapi","pake","tp","atau","far","blm","kira","soal","ku","pdhl","masa","ya","jg",
    "seperti","ternyata","bln","terus","sdh","gitu","begitu","yaa","tahun","ng",
    "padan","klo","jd","biar","apa","gw","halo","huft","oleh","nih","gak","ga","gaa",
    "nggak","ngga","enggak","deh","dong","sih","weh","wah","ih","ah","oh","eh","hmm",
    "hm","haha","hehe","hihi","wkwk","wkwkwk","banget","bgt","emang","memang","mah",
    "nah","kan","kn","tuh","lg","udh","dah","udah","skrg","sekarang","br","baru",
    "mau","mo","mw","yuk","yukk","ok","oke","okay","okey","iya","iyaa","iyaaa",
    "tidak","tak","bukan","jangan","belum","blm","sdh","udah","dgn","dg","sm","sama",
    "jg","juga","utk","untuk","dr","dari","pd","ada","krn","karena","karna","krna",
    "tp","tapi","ttg","tentang","kak",
])

NEGATION_WORDS = {
    "tidak","tak","bukan","jangan","belum","ga","gak","nggak","ngga","enggak","g","nggk",
}

try:
    STOPWORDS_NLTK = set(stopwords.words("indonesian"))
except Exception:
    STOPWORDS_NLTK = set()

ALL_STOPWORDS = (STOPWORDS_NLTK | STOPWORDS_CUSTOM) - NEGATION_WORDS


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return text


def normalize_slang(tokens):
    return [SLANG_DICT.get(w, w) for w in tokens]


def remove_stopwords(tokens):
    return [t for t in tokens if t not in ALL_STOPWORDS and t.strip()]


def handle_negation(tokens):
    result, skip = [], 0
    for i in range(len(tokens)):
        if skip:
            skip -= 1
            continue
        if tokens[i] in NEGATION_WORDS and i + 1 < len(tokens):
            result.append(tokens[i] + "_" + tokens[i + 1])
            skip = 1
        else:
            result.append(tokens[i])
    return result


@st.cache_resource(show_spinner=False)
def get_stemmer():
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        return StemmerFactory().create_stemmer()
    except ImportError:
        return None


@st.cache_resource(show_spinner=False)
def load_lexicon():
    try:
        pos_df = pd.read_csv(
            "https://raw.githubusercontent.com/fajri91/InSet/master/positive.tsv",
            sep="\t", header=None, names=["word", "weight"],
        )
        neg_df = pd.read_csv(
            "https://raw.githubusercontent.com/fajri91/InSet/master/negative.tsv",
            sep="\t", header=None, names=["word", "weight"],
        )
        pos_df["weight"] = pd.to_numeric(pos_df["weight"], errors="coerce").fillna(0)
        neg_df["weight"] = pd.to_numeric(neg_df["weight"], errors="coerce").fillna(0)
        return dict(zip(pos_df["word"], pos_df["weight"])), dict(zip(neg_df["word"], neg_df["weight"]))
    except Exception:
        return {}, {}


def preprocess_df(df: pd.DataFrame, with_stemming: bool = True) -> pd.DataFrame:
    stemmer = get_stemmer() if with_stemming else None

    df = df.copy()
    df["clean_text"]  = df["komentar"].apply(clean_text)
    df["tokens"]      = df["clean_text"].apply(lambda x: re.findall(r"\b\w+\b", x))
    df["normalized"]  = df["tokens"].apply(normalize_slang)
    df["no_stopword"] = df["normalized"].apply(remove_stopwords)
    df["negation"]    = df["no_stopword"].apply(handle_negation)

    if stemmer:
        df["stems"]     = df["negation"].apply(lambda toks: [stemmer.stem(w) for w in toks])
    else:
        df["stems"]     = df["negation"]

    df["stem_text"]  = df["stems"].apply(lambda x: " ".join(x))
    df["length"]     = df["stem_text"].astype(str).apply(len)
    df["token_count"] = df["stems"].apply(len)
    df["tanggal_dt"] = pd.to_datetime(df["tanggal"], errors="coerce", utc=True)
    return df


def label_with_lexicon(df: pd.DataFrame) -> pd.DataFrame:
    pos_dict, neg_dict = load_lexicon()

    def score(tokens):
        s = 0
        for w in tokens:
            if w in pos_dict:
                s += pos_dict[w]
            elif w in neg_dict:
                s += neg_dict[w]
        return s

    def to_label(s):
        if s > 0:   return 1   # Positif
        if s < 0:   return 0   # Negatif
        return 2               # Netral

    df = df.copy()
    df["sentiment_score"] = df["stems"].apply(score)
    df["label"]           = df["sentiment_score"].apply(to_label)
    return df


# ─────────────────────────────────────────────
#  PLOT HELPERS  (return fig, not show)
# ─────────────────────────────────────────────
COLORS = {"pos": "#5A8FBF", "neg": "#E07B54", "neu": "#6DBF6D", "acc": "#64ffda"}
BG     = "#1e2130"
TEXT   = "#ccd6f6"


def _fig(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2e3250")
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    return fig, ax


def plot_dist(series, title, xlabel, ylabel, color):
    fig, ax = _fig()
    ax.hist(series.dropna(), bins=30, color=color, alpha=0.85, edgecolor=BG)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    return fig


def plot_bar(keys, vals, title, color, horizontal=False):
    fig, ax = _fig()
    if horizontal:
        ax.barh(list(keys), list(vals), color=color)
        ax.invert_yaxis()
    else:
        ax.bar(list(keys), list(vals), color=color)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(list(keys), rotation=45, ha="right")
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_trend(tren):
    fig, ax = _fig(12, 4)
    ax.plot(tren.index, tren.values, color=COLORS["pos"], linewidth=1.5, marker="o", markersize=3)
    ax.fill_between(tren.index, tren.values, alpha=0.15, color=COLORS["pos"])
    if len(tren) > 0:
        peak = tren.idxmax()
        ax.annotate(
            f"Puncak: {tren.max()}",
            xy=(peak, tren.max()),
            xytext=(peak, tren.max() * 1.12),
            ha="center", fontsize=9, color=COLORS["neg"],
            arrowprops=dict(arrowstyle="->", color=COLORS["neg"]),
        )
    ax.set_title("Tren Komentar BUMI per Hari")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah Komentar")
    plt.tight_layout()
    return fig


def plot_wordcloud(text):
    wc = WordCloud(
        width=800, height=400, background_color="#1e2130",
        colormap="cool", max_words=150,
    ).generate(text or "kosong")
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("WordCloud Komentar BUMI", color=TEXT)
    plt.tight_layout()
    return fig


def plot_confusion(cm):
    fig, ax = _fig(6, 4)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negatif", "Positif"],
        yticklabels=["Negatif", "Positif"],
        ax=ax, linewidths=0.5, linecolor="#2e3250",
    )
    ax.set_title("Confusion Matrix - Naive Bayes")
    ax.set_ylabel("Aktual")
    ax.set_xlabel("Prediksi")
    plt.tight_layout()
    return fig


def plot_sentiment_pie(counts):
    labels = {0: "Negatif", 1: "Positif", 2: "Netral"}
    colors = [COLORS["neg"], COLORS["pos"], COLORS["neu"]]
    sizes  = [counts.get(k, 0) for k in [0, 1, 2]]
    lbls   = [labels[k] for k in [0, 1, 2]]
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    wedges, texts, autotexts = ax.pie(
        sizes, labels=lbls, colors=colors,
        autopct="%1.1f%%", startangle=140,
        pctdistance=0.82,
        wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
    )
    for t in texts + autotexts:
        t.set_color(TEXT)
    ax.set_title("Distribusi Sentimen", color=TEXT)
    plt.tight_layout()
    return fig


def get_top_bigram(corpus, n=10):
    vec = CountVectorizer(ngram_range=(2, 2), max_features=1000)
    try:
        vec.fit(corpus)
        bag = vec.transform(corpus)
        sum_w = bag.sum(axis=0)
        freq = [(w, sum_w[0, idx]) for w, idx in vec.vocabulary_.items()]
        freq = sorted(freq, key=lambda x: x[1], reverse=True)
        return freq[:n]
    except Exception:
        return []


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 BUMI Sentiment Dashboard")
    st.markdown("Analisis sentimen komentar saham **BUMI** dari Stockbit.")
    st.markdown("---")

    st.markdown("### 📁 Upload Data")
    uploaded = st.file_uploader(
        "Upload file CSV hasil scraping",
        type=["csv"],
        help="File CSV harus memiliki kolom: stream_id, username, fullname, komentar, tanggal, likes, replies, topics",
    )

    st.markdown("---")

    use_stemming = st.checkbox("Gunakan Stemming (Sastrawi)", value=False, help="Aktifkan jika library Sastrawi terinstall. Proses lebih lambat.")
    st.markdown("---")
    st.markdown(
        "<small style='color:#8892b0'>Project: Analisis Diskusi Teks Terkait Saham<br>"
        "Model: Naive Bayes + Lexicon InSet<br>"
        "Data Source: Stockbit Stream</small>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
#  MAIN CONTENT
# ─────────────────────────────────────────────
st.markdown("# 📊 Dashboard Analisis Sentimen Saham BUMI")
st.markdown("Analisis teks komentar investor di platform Stockbit menggunakan Naive Bayes & Leksikon InSet.")
st.markdown("---")

# ── Load / sample data ──────────────────────
if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
        required_cols = {"komentar", "likes", "tanggal"}
        if not required_cols.issubset(raw_df.columns):
            st.error(f"File CSV harus mengandung kolom: {required_cols}. Kolom ditemukan: {set(raw_df.columns)}")
            st.stop()
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        st.stop()

    with st.spinner("⏳ Preprocessing data... (ini mungkin butuh beberapa menit)"):
        df = preprocess_df(raw_df, with_stemming=use_stemming)
        df = label_with_lexicon(df)

    st.success(f"✅ Data berhasil dimuat! Total: **{len(df):,}** komentar.")

else:
    # ── Demo / Sample data ──────────────────
    st.info("⬆️ Silakan upload file CSV hasil scraping di sidebar. Menampilkan data simulasi untuk demo.")

    np.random.seed(42)
    n = 400
    random_dates = pd.date_range("2024-01-01", periods=n, freq="2h", tz="UTC")
    sample_komentar = [
        "bumi naik terus mantap sekali",
        "harga bumi turun parah rugi banget",
        "hold saja tunggu momentum",
        "bumi masih sideways tidak ada pergerakan",
        "bullish bumi target harga naik signifikan",
        "cut loss bumi terlalu lama tidak naik",
        "fundamental bumi bagus jangka panjang",
        "waspada bumi banyak bandar",
        "bumi rebound setelah koreksi",
        "tidak yakin bumi bisa naik lagi",
    ]
    raw_df = pd.DataFrame({
        "stream_id" : range(1, n + 1),
        "username"  : [f"user_{i % 50}" for i in range(n)],
        "fullname"  : [f"User {i % 50}" for i in range(n)],
        "komentar"  : [sample_komentar[i % len(sample_komentar)] for i in range(n)],
        "tanggal"   : [str(d) for d in random_dates],
        "likes"     : np.random.randint(0, 50, n),
        "replies"   : np.random.randint(0, 20, n),
        "topics"    : ["BUMI"] * n,
    })

    with st.spinner("⏳ Menyiapkan data demo..."):
        df = preprocess_df(raw_df, with_stemming=False)
        df = label_with_lexicon(df)


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Overview",
    "🔍 EDA",
    "💬 Sentimen",
    "🤖 Model Naive Bayes",
    "📄 Data",
])


# ══════════════════════════════════════════════
#  TAB 1 — OVERVIEW
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Ringkasan Data</div>', unsafe_allow_html=True)

    label_counts = df["label"].value_counts()
    pos  = int(label_counts.get(1, 0))
    neg  = int(label_counts.get(0, 0))
    neu  = int(label_counts.get(2, 0))
    total = len(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📝 Total Komentar", f"{total:,}")
    c2.metric("✅ Positif", f"{pos:,}", f"{pos/total*100:.1f}%")
    c3.metric("❌ Negatif", f"{neg:,}", f"{neg/total*100:.1f}%")
    c4.metric("➖ Netral", f"{neu:,}", f"{neu/total*100:.1f}%")

    st.markdown("---")

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown('<div class="section-header">Distribusi Sentimen</div>', unsafe_allow_html=True)
        st.pyplot(plot_sentiment_pie({0: neg, 1: pos, 2: neu}))

    with col_b:
        st.markdown('<div class="section-header">Tren Komentar per Hari</div>', unsafe_allow_html=True)
        tren = (
            df.set_index("tanggal_dt")
            .resample("D")["stream_id"]
            .count()
            .fillna(0)
        )
        st.pyplot(plot_trend(tren))

    st.markdown("---")
    st.markdown('<div class="section-header">WordCloud Semua Komentar</div>', unsafe_allow_html=True)
    full_text = " ".join(df["stem_text"].dropna().astype(str))
    st.pyplot(plot_wordcloud(full_text))


# ══════════════════════════════════════════════
#  TAB 2 — EDA
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Distribusi Panjang Dokumen & Token</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_dist(df["length"], "Distribusi Panjang Karakter", "Panjang Karakter", "Jumlah Komentar", COLORS["pos"]))
    with c2:
        st.pyplot(plot_dist(df["token_count"], "Distribusi Jumlah Token", "Jumlah Token", "Jumlah Komentar", COLORS["neg"]))

    st.markdown('<div class="section-header">Distribusi Likes & Replies</div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        st.pyplot(plot_dist(df["likes"], "Distribusi Likes", "Jumlah Likes", "Jumlah Komentar", COLORS["pos"]))
    with c4:
        st.pyplot(plot_dist(df["replies"], "Distribusi Replies", "Jumlah Replies", "Jumlah Komentar", COLORS["neg"]))

    st.markdown('<div class="section-header">Top 10 User Paling Aktif</div>', unsafe_allow_html=True)
    top_users = df["username"].value_counts().head(10)
    st.pyplot(plot_bar(top_users.index, top_users.values, "Top 10 User Paling Aktif", COLORS["pos"], horizontal=True))

    st.markdown('<div class="section-header">10 Kata Paling Sering Muncul</div>', unsafe_allow_html=True)
    text   = " ".join(df["stem_text"].dropna().astype(str))
    words  = text.lower().split()
    word_counts = Counter(words)
    common = dict(word_counts.most_common(10))
    st.pyplot(plot_bar(common.keys(), common.values(), "10 Kata Paling Sering Muncul", COLORS["pos"]))

    st.markdown('<div class="section-header">Top 10 Bigram</div>', unsafe_allow_html=True)
    bigrams = get_top_bigram(df["stem_text"].dropna())
    if bigrams:
        bg_df = pd.DataFrame(bigrams, columns=["Bigram", "Frekuensi"])
        st.pyplot(plot_bar(bg_df["Bigram"], bg_df["Frekuensi"], "Top 10 Bigram Keseluruhan", COLORS["neu"], horizontal=True))
    else:
        st.warning("Tidak cukup data untuk bigram.")

    st.markdown("---")
    st.markdown("**Statistik Deskriptif**")
    st.dataframe(
        df[["length", "token_count", "likes", "replies"]].describe().round(2),
        use_container_width=True,
    )


# ══════════════════════════════════════════════
#  TAB 3 — SENTIMEN
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Distribusi Label Sentimen</div>', unsafe_allow_html=True)

    label_map  = {0: "Negatif", 1: "Positif", 2: "Netral"}
    label_cols = {0: COLORS["neg"], 1: COLORS["pos"], 2: COLORS["neu"]}

    lc = df["label"].value_counts().sort_index()
    lc.index = [label_map[i] for i in lc.index]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(
            pd.DataFrame({"Sentimen": lc.index, "Jumlah": lc.values}).set_index("Sentimen"),
            use_container_width=True,
        )
    with c2:
        fig, ax = _fig(8, 4)
        ax.bar(lc.index, lc.values, color=[COLORS["neg"], COLORS["pos"], COLORS["neu"]])
        ax.set_title("Distribusi Sentimen (Leksikon InSet)")
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown('<div class="section-header">WordCloud per Sentimen</div>', unsafe_allow_html=True)
    wc_cols = st.columns(3)
    for idx, (lbl, name) in enumerate([(1, "Positif"), (0, "Negatif"), (2, "Netral")]):
        subset = df[df["label"] == lbl]["stem_text"].dropna()
        txt    = " ".join(subset.astype(str))
        with wc_cols[idx]:
            st.markdown(f"**{name}** ({len(subset):,} komentar)")
            st.pyplot(plot_wordcloud(txt))

    st.markdown('<div class="section-header">Bigram per Sentimen</div>', unsafe_allow_html=True)
    for lbl, name in [(1, "Positif"), (0, "Negatif"), (2, "Netral")]:
        corpus = df[df["label"] == lbl]["stem_text"].dropna()
        if len(corpus) < 5:
            continue
        bigrams = get_top_bigram(corpus)
        if not bigrams:
            continue
        bg_df = pd.DataFrame(bigrams, columns=["Bigram", "Frekuensi"])
        color = label_cols[lbl]
        st.markdown(f"**{name}**")
        st.pyplot(plot_bar(bg_df["Bigram"], bg_df["Frekuensi"], f"Top 10 Bigram — {name}", color, horizontal=True))

    st.markdown('<div class="section-header">Contoh Komentar per Label</div>', unsafe_allow_html=True)
    for lbl, name in [(1, "Positif"), (0, "Negatif"), (2, "Netral")]:
        with st.expander(f"💬 {name} — 5 Contoh"):
            sample = df[df["label"] == lbl][["komentar", "sentiment_score"]].head(5)
            st.dataframe(sample.rename(columns={"komentar": "Komentar", "sentiment_score": "Skor"}), use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 4 — MODEL NAIVE BAYES
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Klasifikasi Naive Bayes (Positif vs Negatif)</div>', unsafe_allow_html=True)

    df_model = df[df["label"] != 2].copy()
    df_model["label"] = df_model["label"].astype(int)

    if len(df_model) < 20:
        st.warning("Data terlalu sedikit untuk training model. Upload data yang lebih banyak.")
    else:
        X = df_model["stem_text"]
        y = df_model["label"]

        test_size = st.slider("Ukuran Test Set (%)", 10, 40, 20, 5) / 100
        max_feat  = st.slider("Max Features TF-IDF", 100, 2000, 1000, 100)

        if st.button("🚀 Jalankan Model Naive Bayes"):
            with st.spinner("Training model..."):
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )
                tfidf = TfidfVectorizer(max_features=max_feat)
                X_train_v = tfidf.fit_transform(X_train)
                X_test_v  = tfidf.transform(X_test)

                nb = MultinomialNB()
                nb.fit(X_train_v, y_train)
                y_pred = nb.predict(X_test_v)

                acc = accuracy_score(y_test, y_pred)
                cm  = confusion_matrix(y_test, y_pred)
                cr  = classification_report(y_test, y_pred, target_names=["Negatif", "Positif"], output_dict=True)
                cr_df = pd.DataFrame(cr).T.drop(["accuracy"], errors="ignore")

            # Metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🎯 Accuracy", f"{acc*100:.2f}%")
            m2.metric("📊 Train Data", f"{len(X_train):,}")
            m3.metric("🧪 Test Data", f"{len(X_test):,}")
            m4.metric("📐 TF-IDF Features", f"{X_train_v.shape[1]:,}")

            st.markdown("---")
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("**Confusion Matrix**")
                st.pyplot(plot_confusion(cm))
            with c2:
                st.markdown("**Classification Report**")
                st.dataframe(cr_df.round(3), use_container_width=True)

            st.markdown('<div class="section-header">Distribusi Hasil Prediksi</div>', unsafe_allow_html=True)
            pred_counts = pd.Series(y_pred).value_counts()
            pred_labels = {0: "Negatif", 1: "Positif"}
            pc = {pred_labels.get(k, str(k)): v for k, v in pred_counts.items()}
            st.pyplot(plot_bar(pc.keys(), pc.values(), "Distribusi Hasil Prediksi", [COLORS["neg"], COLORS["pos"]]))

        else:
            st.info("👆 Klik tombol di atas untuk menjalankan model Naive Bayes.")


# ══════════════════════════════════════════════
#  TAB 5 — DATA
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">Data Komentar (setelah preprocessing)</div>', unsafe_allow_html=True)

    search = st.text_input("🔎 Filter komentar (kata kunci):", "")
    label_filter = st.multiselect(
        "Filter Sentimen:",
        options=["Positif", "Negatif", "Netral"],
        default=["Positif", "Negatif", "Netral"],
    )
    label_inv = {"Positif": 1, "Negatif": 0, "Netral": 2}
    selected_labels = [label_inv[x] for x in label_filter]

    view_df = df[df["label"].isin(selected_labels)]
    if search:
        view_df = view_df[view_df["komentar"].str.contains(search, case=False, na=False)]

    display_cols = ["username", "komentar", "stem_text", "label", "sentiment_score", "likes", "replies", "tanggal"]
    display_cols = [c for c in display_cols if c in view_df.columns]

    st.markdown(f"Menampilkan **{len(view_df):,}** baris")
    st.dataframe(
        view_df[display_cols].rename(columns={
            "username": "User", "komentar": "Komentar",
            "stem_text": "Setelah Preprocessing", "label": "Label",
            "sentiment_score": "Skor Sentimen",
            "likes": "Likes", "replies": "Replies", "tanggal": "Tanggal",
        }),
        use_container_width=True,
        height=450,
    )

    st.markdown("---")
    csv_dl = view_df[display_cols].to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        label="⬇️ Download Data (CSV)",
        data=csv_dl,
        file_name=f"hasil_sentimen_BUMI_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )
