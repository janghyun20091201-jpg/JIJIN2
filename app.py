# 전세계 지진 군집 분석 머신러닝 모델 (K-means, K=3)
#
# 동작 방식:
#   1) quake_model.pkl + scaler.pkl 로드 시도
#   2) 실패하면 (예: sklearn 버전 차이) quake.csv 로 자동 재학습
#   3) 위도·경도를 입력하면 → 지도에 표시 + 주변 지진 기반 위험도 판단
#
# 필요한 파일: quake.csv  (quake_model.pkl, scaler.pkl 은 있으면 사용)

import os
import tempfile
import urllib.request
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib as mpl


# ═════════════════════════════════════════════════════════════
# 페이지 설정 + 커스텀 디자인(CSS)
# ═════════════════════════════════════════════════════════════
st.set_page_config(page_title="전세계 지진 군집 분석", page_icon="🌏", layout="wide")

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Segoe UI', 'Malgun Gothic', sans-serif; }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 45%, #06b6d4 100%);
        padding: 34px 38px; border-radius: 18px; color: #fff;
        box-shadow: 0 10px 30px rgba(37,99,235,0.25); margin-bottom: 22px;
    }
    .hero h1 { margin: 0; font-size: 34px; font-weight: 800; letter-spacing: -0.5px; }
    .hero p  { margin: 8px 0 0; font-size: 16px; opacity: 0.92; }
    .risk-badge {
        display: inline-block; padding: 18px 26px; border-radius: 16px;
        color: #fff; font-size: 22px; font-weight: 800; width: 100%;
        text-align: center; box-shadow: 0 8px 20px rgba(0,0,0,0.12);
    }
    .risk-high { background: linear-gradient(135deg,#dc2626,#991b1b); }
    .risk-mid  { background: linear-gradient(135deg,#f59e0b,#d97706); }
    .risk-low  { background: linear-gradient(135deg,#16a34a,#15803d); }
    .risk-none { background: linear-gradient(135deg,#64748b,#475569); }
    .info-card {
        background: #f8fafc; border: 1px solid #e2e8f0; border-left: 6px solid #2563eb;
        border-radius: 12px; padding: 16px 20px; margin-bottom: 12px;
    }
    .info-card b { color: #1e3a8a; }
    div[data-testid="stMetric"] {
        background: #fff; border: 1px solid #e2e8f0; border-radius: 14px;
        padding: 14px 18px; box-shadow: 0 4px 12px rgba(15,23,42,0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ═════════════════════════════════════════════════════════════
# 한글 폰트 설정
# ═════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def setup_korean_font():
    mpl.rcParams["axes.unicode_minus"] = False
    local_candidates = [
        "C:/Windows/Fonts/malgun.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for path in local_candidates:
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                name = fm.FontProperties(fname=path).get_name()
                mpl.rc("font", family=name)
                return name
            except Exception:
                pass
    font_url = ("https://github.com/google/fonts/raw/main/"
                "ofl/nanumgothic/NanumGothic-Regular.ttf")
    cache_dir = os.path.join(tempfile.gettempdir(), "kfonts")
    os.makedirs(cache_dir, exist_ok=True)
    font_path = os.path.join(cache_dir, "NanumGothic-Regular.ttf")
    try:
        if not os.path.exists(font_path) or os.path.getsize(font_path) < 100_000:
            urllib.request.urlretrieve(font_url, font_path)
        fm.fontManager.addfont(font_path)
        name = fm.FontProperties(fname=font_path).get_name()
        mpl.rc("font", family=name)
        return name
    except Exception:
        return None


try:
    import koreanize_matplotlib  # noqa: F401
except ImportError:
    pass

KOREAN_FONT = setup_korean_font()
APP_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["영향도", "규모", "진원깊이"]


# ═════════════════════════════════════════════════════════════
# 유틸 함수
# ═════════════════════════════════════════════════════════════
def load_csv_robust(path):
    for enc in ("utf-8", "utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def rebuild_from_csv(df):
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    X = df[FEATURES]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    model.fit(X_scaled)
    return model, scaler


def compute_risk_labels(df):
    """군집 평균(규모↑·영향도↑·진원깊이↓ = 위험)으로 고/중/저위험 자동 부여"""
    agg = df.groupby("cluster")[FEATURES].mean()

    def norm(s):
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng > 0 else s * 0.0

    score = (norm(agg["규모"]) * 0.45 + norm(agg["영향도"]) * 0.35
             + (1 - norm(agg["진원깊이"])) * 0.20)
    order = score.sort_values(ascending=False).index.tolist()
    labels = ["고위험", "중위험", "저위험"]
    grade_map = {int(c): (labels[i] if i < len(labels) else "저위험")
                 for i, c in enumerate(order)}
    return grade_map, agg


def haversine(lat1, lon1, lat2, lon2):
    """두 지점(배열 가능) 사이 거리(km)"""
    R = 6371.0
    lat1, lon1 = np.radians(lat1), np.radians(lon1)
    lat2, lon2 = np.radians(lat2), np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


RISK_STYLE = {
    "고위험": ("risk-high", "🔴", "주변에 얕고 강한 지진이 많은 고위험 지역입니다. 적극적인 내진 대비가 필요합니다."),
    "중위험": ("risk-mid", "🟠", "강진이 발생하지만 진원이 깊은 편이라 지표 피해가 다소 완화되는 지역입니다."),
    "저위험": ("risk-low", "🟢", "주변 지진의 규모·영향도가 낮아 비교적 안전한 지역입니다."),
    "판단보류": ("risk-none", "⚪", "입력 지점 주변에 기록된 지진이 거의 없습니다. 지진 활동이 드문 안정 지역으로 보입니다."),
}


# ═════════════════════════════════════════════════════════════
# 헤더
# ═════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="hero">
        <h1>🌏 전세계 지진 군집 분석 머신러닝 모델</h1>
        <p>위도·경도를 입력하면 세계 지도에 지점을 표시하고,
        주변 지진들의 K-means(K=3) 군집을 기반으로 위험도를 판단합니다.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("머신러닝 모델 설계 실습")
st.sidebar.caption("K-means 군집화 · K=3 · 전세계 지진")


# ═════════════════════════════════════════════════════════════
# 모델 / 스케일러 / 데이터 로드
# ═════════════════════════════════════════════════════════════
model = scaler = df = None
model_path = os.path.join(APP_DIR, "quake_model.pkl")
scaler_path = os.path.join(APP_DIR, "scaler.pkl")
df_path = os.path.join(APP_DIR, "quake.csv")

try:
    df = load_csv_robust(df_path)
except Exception as e:
    st.error(f"quake.csv 로드 실패: {type(e).__name__}: {e}")
    st.stop()

for col in FEATURES + ["위도", "경도"]:
    if col not in df.columns:
        st.error(f"quake.csv 에 '{col}' 컬럼이 없습니다. 필요한 컬럼: 위도, 경도, 영향도, 규모, 진원깊이")
        st.stop()

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    _ = model.predict(scaler.transform(df[FEATURES].head(1)))
    df["cluster"] = model.predict(scaler.transform(df[FEATURES]))
    st.sidebar.success("✅ 저장된 모델(pkl) 로드 성공")
except Exception as e:
    st.sidebar.info(f"⚙️ 저장된 모델 사용 불가 → 재학습합니다. (원인: {type(e).__name__})")
    try:
        model, scaler = rebuild_from_csv(df)
        df["cluster"] = model.predict(scaler.transform(df[FEATURES]))
        st.sidebar.success("✅ 재학습 완료 (K=3, random_state=42)")
    except Exception as e2:
        st.error(f"재학습 실패: {type(e2).__name__}: {e2}")
        st.stop()


# ═════════════════════════════════════════════════════════════
# 위험등급 + 색상 + 사이드바
# ═════════════════════════════════════════════════════════════
grade_map, agg = compute_risk_labels(df)
GRADE_COLOR = {"고위험": "#ef4444", "중위험": "#f59e0b", "저위험": "#22c55e"}
CLUSTER_COLORS = {c: GRADE_COLOR[g] for c, g in grade_map.items()}

sidebar_lines = ["**군집 정보 (K=3)**"]
for c in sorted(grade_map.keys()):
    n = int((df["cluster"] == c).sum())
    row = agg.loc[c]
    sidebar_lines.append(
        f"- **{c}번 · {grade_map[c]}** ({n}건 · 규모 {row['규모']:.1f} · 깊이 {row['진원깊이']:.0f}km)"
    )
st.sidebar.markdown("\n".join(sidebar_lines))
st.sidebar.caption(f"전체 지진 데이터: {len(df):,}건")


# ═════════════════════════════════════════════════════════════
# 입력: 위도 / 경도 만
# ═════════════════════════════════════════════════════════════
st.subheader("📍 좌표 입력 (위도 · 경도)")
c1, c2 = st.columns(2)
with c1:
    lat = st.number_input("위도 (Latitude)", -90.0, 90.0, 37.5, 0.1, format="%.3f")
with c2:
    lon = st.number_input("경도 (Longitude)", -180.0, 180.0, 127.0, 0.1, format="%.3f")

K_NEIGHBORS = st.slider("주변 지진 참조 개수 (k)", 5, 50, 20)


# ═════════════════════════════════════════════════════════════
# 예측: 주변 지진 기반 위험도
# ═════════════════════════════════════════════════════════════
if st.button("🔍 위험도 판단하기", type="primary", use_container_width=True):
    try:
        dist = haversine(lat, lon, df["위도"].values, df["경도"].values)
        order = np.argsort(dist)[:K_NEIGHBORS]
        near = df.iloc[order].copy()
        near_dist = dist[order]
        nearest_km = float(near_dist[0])

        # 너무 멀면(주변에 지진 거의 없음) 판단 보류
        if nearest_km > 1500:
            grade = "판단보류"
            dom_cluster = None
        else:
            # 거리가 가까운 지진에 가중치 → 우세 군집
            w = 1.0 / (near_dist + 50.0)
            cluster_weight = near.groupby("cluster").apply(
                lambda g: w[np.isin(order, g.index)].sum() if False else None
            )
            # 단순·안정적 집계: 군집별 가중합
            cw = {}
            for idx, c in zip(order, near["cluster"].values):
                cw[int(c)] = cw.get(int(c), 0.0) + 1.0 / (dist[idx] + 50.0)
            dom_cluster = int(max(cw, key=cw.get))
            grade = grade_map.get(dom_cluster, "저위험")

        css_cls, emoji, desc = RISK_STYLE[grade]
        st.divider()

        r1, r2 = st.columns([1, 1.4])
        with r1:
            sub = f"{dom_cluster}번 군집" if dom_cluster is not None else "해당 없음"
            st.markdown(
                f'<div class="risk-badge {css_cls}">{emoji} {grade}<br>'
                f'<span style="font-size:15px;font-weight:600;">{sub}</span></div>',
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                f'<div class="info-card"><b>판단 결과</b><br>{desc}<br><br>'
                f'<b>입력 좌표</b> : 위도 {lat:.3f}, 경도 {lon:.3f}<br>'
                f'<b>가장 가까운 지진</b> : {nearest_km:,.0f} km</div>',
                unsafe_allow_html=True,
            )

        # 주변 지진 평균 특성
        m1, m2, m3 = st.columns(3)
        m1.metric("주변 평균 규모", f"{near['규모'].mean():.1f}")
        m2.metric("주변 평균 진원깊이", f"{near['진원깊이'].mean():.0f} km")
        m3.metric("주변 평균 영향도", f"{near['영향도'].mean():.0f}")

        # ── 세계 지도 ──────────────────────────────
        st.subheader("🗺️ 전세계 지진 분포 & 입력 지점")
        show = df.sample(min(5000, len(df)), random_state=0).copy()
        map_df = pd.DataFrame({
            "lat": show["위도"].values,
            "lon": show["경도"].values,
            "color": [CLUSTER_COLORS.get(int(c), "#94a3b8") for c in show["cluster"].values],
            "size": 25000,
        })
        point = pd.DataFrame({"lat": [lat], "lon": [lon],
                              "color": ["#1d4ed8"], "size": [400000]})
        map_df = pd.concat([map_df, point], ignore_index=True)
        st.map(map_df, latitude="lat", longitude="lon", size="size", color="color")
        st.caption("🔵 큰 파란 점 = 입력 지점 / 🔴 고위험 · 🟠 중위험 · 🟢 저위험 (전세계 지진 5,000건)")

        # ── 세계 산점도 (경도 vs 위도) ──────────────
        st.subheader("📊 군집별 세계 분포 (경도 vs 위도)")
        fig, ax = plt.subplots(figsize=(13, 6.5))
        for c in sorted(df["cluster"].unique()):
            s_ = df[df["cluster"] == c]
            ax.scatter(s_["경도"], s_["위도"], s=8, alpha=0.45,
                       color=CLUSTER_COLORS.get(int(c)),
                       label=f"{int(c)}번 ({grade_map.get(int(c))})")
        ax.scatter(lon, lat, c="#1d4ed8", s=420, marker="X",
                   edgecolors="white", linewidths=2, zorder=5, label="입력 지점")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("경도")
        ax.set_ylabel("위도")
        ax.set_title("전세계 지진 군집 분포")
        ax.legend(fontsize=9, loc="lower left")
        ax.grid(alpha=0.2)
        st.pyplot(fig)
        plt.close(fig)

    except Exception as e:
        st.error(f"위험도 판단 실패: {type(e).__name__}: {e}")