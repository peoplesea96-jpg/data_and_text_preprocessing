import streamlit as st
import pandas as pd
from collections import Counter
from wordcloud import WordCloud
from kiwipiepy import Kiwi 
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os, re

# ══════════════════════════════════════════
# 페이지 설정
# ══════════════════════════════════════════
st.set_page_config(
    page_title = "📰 뉴스 키워드 분석기",
    page_icon  = "📰",
    layout     = "wide"
)

# ══════════════════════════════════════════
# 한글 폰트 설정 (Windows 환경)
# ══════════════════════════════════════════
@st.cache_resource
def load_font():
    font_paths = [
        "C:/Windows/Fonts/malgun.ttf",       # 맑은 고딕 (Windows)
        "C:/Windows/Fonts/NanumGothic.ttf",  # 나눔고딕
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",  # Linux
    ]
    for path in font_paths:
        if os.path.exists(path):
            return path
    return None

font_path = load_font()
if font_path:
    fm.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = fm.FontProperties(fname=font_path).get_name()
plt.rcParams["axes.unicode_minus"] = False

# ══════════════════════════════════════════
# 데이터 로드
# ══════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("news_data.csv", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["title", "query"])
    return df

# ══════════════════════════════════════════
# Okt 형태소 분석기 로드
# ══════════════════════════════════════════
@st.cache_resource
def load_kiwi():
    return Kiwi()                             # ✅ Kiwi() → Okt()

# ══════════════════════════════════════════
# 불용어 정의
# ══════════════════════════════════════════
STOPWORDS = set([
    "이","그","저","것","수","등","및","를","을","에","의","가","은","는",
    "로","으로","에서","이다","있다","하다","기자","뉴스","보도","기사",
    "오늘","어제","지난","최근","현재","이후","앞서","이에","이를",
    "또한","하지만","그러나","그리고","따라서","때문","위해","통해",
    "대해","관련","했다","밝혔다","말했다","전했다","라고","라며",
    "한다","된다","있는","없는","되는","하는","명","개","원","건",
])

# ══════════════════════════════════════════
# 형태소 분석 + 키워드 추출 함수 (Okt 버전)
# ══════════════════════════════════════════
@st.cache_data
def extract_keywords(texts, top_n=50):
    kiwi   = load_kiwi()
    tokens = []

    for text in texts:
        if not isinstance(text, str) or not text.strip():
            continue

        text = re.sub(r"[^가-힣\s]", " ", text)   # 한글만 유지

        # ✅ Kiwi는 analyze() 대신 tokenize() 사용
        result = kiwi.tokenize(text)

        for token in result:
            word = token.form      # 단어
            pos  = token.tag       # 품사 태그

            # NNG(일반명사), NNP(고유명사)만 추출
            if (str(pos) in ["NNG", "NNP"]
                    and len(word) > 1
                    and word not in STOPWORDS
            ):
                tokens.append(word)

    counter = Counter(tokens)
    return counter.most_common(top_n)

# ══════════════════════════════════════════
# 워드클라우드 생성 함수
# ══════════════════════════════════════════
def make_wordcloud(keyword_dict):
    wc = WordCloud(
        font_path        = font_path,
        background_color = "white",
        width            = 800,
        height           = 400,
        max_words        = 50,
        colormap         = "Blues",
    )
    wc.generate_from_frequencies(keyword_dict)
    return wc

# ══════════════════════════════════════════
# 메인 앱 UI
# ══════════════════════════════════════════
st.title("📰 뉴스 키워드 분석기")
st.markdown("뉴스 주제별 키워드를 **워드클라우드**와 **TOP 10 테이블**로 분석합니다.")
st.divider()

# ── 데이터 로드 ──
try:
    df = load_data()
except FileNotFoundError:
    st.error("❌ news_data.csv 파일을 찾을 수 없습니다.")
    st.stop()

# ── 사이드바: 주제 선택 ──
st.sidebar.header("⚙️ 설정")
st.sidebar.markdown(f"📦 전체 기사 수: **{len(df):,}건**")
st.sidebar.markdown(f"📂 주제 수: **{df['query'].nunique()}개**")
st.sidebar.divider()

querys   = ["전체"] + sorted(df["query"].unique().tolist())
selected = st.sidebar.selectbox("📌 주제 선택", querys)
top_n    = st.sidebar.slider("🔢 키워드 개수", 10, 100, 50, 10)

# ── 데이터 필터링 ──
df_filtered = df if selected == "전체" else df[df["query"] == selected]
st.sidebar.markdown(f"📰 선택된 기사 수: **{len(df_filtered):,}건**")

# ── 키워드 추출 ──
with st.spinner("🔍 형태소 분석 중..."):
    keywords = extract_keywords(tuple(df_filtered["title"].tolist()), top_n=top_n)

if not keywords:
    st.warning("⚠️ 추출된 키워드가 없습니다.")
    st.stop()

keyword_dict = dict(keywords)

# ── 워드클라우드 + TOP 10 ──
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"☁️ 워드클라우드 — {selected}")
    wc      = make_wordcloud(keyword_dict)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

with col2:
    st.subheader("🏆 키워드 TOP 10")
    df_top10       = pd.DataFrame(keywords[:10], columns=["키워드", "빈도수"])
    df_top10.index = df_top10.index + 1
    st.dataframe(
        df_top10.style.bar(subset=["빈도수"], color="#4C9BE8"),
        use_container_width=True,
        height=385
    )

# ── 막대 차트 ──
st.divider()
st.subheader("📊 키워드 빈도 차트 — 상위 20개")
df_chart = pd.DataFrame(keywords[:20], columns=["키워드", "빈도수"])
st.bar_chart(df_chart.set_index("키워드"))

# ── 원본 데이터 미리보기 ──
with st.expander("📋 원본 데이터 미리보기"):

    # 실제 df에 존재하는 컬럼만 필터링 (중복 제거)
    preview_cols = ["query", "title", "body", "topic"]
    valid_cols   = list(dict.fromkeys(          # 순서 유지하며 중복 제거
        col for col in preview_cols
        if col in df_filtered.columns
    ))

    st.markdown(f"📋 표시 컬럼: `{valid_cols}`")
    st.dataframe(
        df_filtered[valid_cols].head(10),
        use_container_width=True
    )
