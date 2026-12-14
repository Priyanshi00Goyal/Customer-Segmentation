
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Aura | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Mall_Customers.csv"
MODEL_DIR = BASE_DIR / "models"


# ============================================================
# 3. LIGHT THEME DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        color-scheme: light;
        --primary: #7954D6;
        --primary-dark: #603BC0;
        --primary-light: #F0EBFF;
        --lavender: #E8DEFF;
        --ink: #24213A;
        --muted: #77758B;
        --border: #EAE6F3;
        --surface: #FFFFFF;
        --canvas: #F8F7FC;
        --green: #18866A;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #F8F7FC !important;
        color: #24213A !important;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 90% 0%,
                rgba(193, 173, 255, 0.14), transparent 28%),
            #F8F7FC !important;
    }

    [data-testid="stHeader"] {
        background: rgba(248, 247, 252, 0.92) !important;
    }

    [data-testid="stHeader"] * {
        color: #24213A;
    }

    .block-container {
        max-width: 1500px;
        padding: 1.8rem 2.5rem 3rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: #24213A !important;
        letter-spacing: -0.5px;
    }

    h1 { font-weight: 800 !important; }
    h2 { font-weight: 750 !important; }
    h3 { font-weight: 700 !important; }

    p, label, li {
        color: #59566E;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #FFFFFF !important;
        border-right: 1px solid #EAE6F3;
    }

    section[data-testid="stSidebar"] > div {
        background: #FFFFFF !important;
        padding: 1.4rem 1rem;
    }

    section[data-testid="stSidebar"] * {
        color: #34304A;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 5px;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 11px;
        padding: 10px 12px;
        transition: background 0.2s ease;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #F2EDFF;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
        font-weight: 500;
        font-size: 13px;
    }

    /* Brand */
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 5px 23px;
        margin-bottom: 20px;
        border-bottom: 1px solid #EEEAF5;
    }

    .brand-icon {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 45px;
        height: 45px;
        border-radius: 15px;
        background: linear-gradient(140deg, #A58AF6, #7046D2);
        color: white !important;
        font-size: 24px;
        font-weight: 800;
        box-shadow: 0 6px 16px rgba(121, 84, 214, 0.23);
    }

    .brand-name {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 22px;
        font-weight: 800;
        color: #292440;
        letter-spacing: -1px;
    }

    .brand-caption {
        font-size: 10px;
        letter-spacing: 1.8px;
        font-weight: 700;
        color: #89839E;
        text-transform: uppercase;
        margin-top: 2px;
    }

    /* Hero */
    .hero {
        position: relative;
        overflow: hidden;
        padding: 34px 36px;
        border-radius: 23px;
        background: linear-gradient(
            115deg,
            #F0E9FF 0%,
            #F9F5FF 48%,
            #E8F0FF 100%
        );
        border: 1px solid #E5DBFF;
        margin-bottom: 25px;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 220px;
        height: 220px;
        right: -65px;
        top: -100px;
        border-radius: 50%;
        background: rgba(151, 117, 237, 0.12);
        pointer-events: none;
    }

    .hero-eyebrow {
        display: inline-block;
        color: #7450C5;
        background: rgba(255,255,255,0.72);
        border: 1px solid rgba(121,84,214,0.15);
        padding: 7px 12px;
        border-radius: 30px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.5px;
        margin-bottom: 15px;
    }

    .hero h1 {
        font-size: clamp(29px, 4vw, 43px);
        line-height: 1.18;
        color: #28213F !important;
        margin: 0 0 12px;
    }

    .hero p {
        color: #6B6580;
        max-width: 650px;
        line-height: 1.8;
        font-size: 14px;
        margin: 0;
    }

    /* Section headings */
    .section-label {
        color: #8A82A0;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        margin-bottom: 7px;
    }

    .section-heading {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 22px;
        font-weight: 800;
        color: #292440;
        margin-bottom: 5px;
    }

    .section-description {
        font-size: 13px;
        color: #858197;
        margin-bottom: 18px;
    }

    /* KPI cards */
    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #EAE6F3 !important;
        border-radius: 17px !important;
        padding: 20px 21px !important;
        box-shadow: 0 4px 16px rgba(49, 35, 88, 0.035);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 9px 25px rgba(83, 57, 143, 0.08);
    }

    [data-testid="stMetricLabel"] p {
        color: #858197 !important;
        font-size: 12px !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #30264A !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: clamp(22px, 2.1vw, 30px) !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 11px !important;
    }

    /* Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-color: #EAE6F3 !important;
        border-radius: 17px !important;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(110deg, #8059DF, #6846C7) !important;
        color: #FFFFFF !important;
        border: 1px solid #7650D2 !important;
        border-radius: 11px !important;
        font-weight: 700 !important;
        padding: 0.62rem 1rem !important;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #603BC0 !important;
        border-color: #603BC0 !important;
        box-shadow: 0 5px 16px rgba(121, 84, 214, 0.18);
    }

    /* Inputs */
    .stTextInput input,
    .stNumberInput input {
        background: #FFFFFF !important;
        color: #30264A !important;
        border-color: #DDD5EF !important;
        border-radius: 10px !important;
    }

    [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border-color: #DDD5EF !important;
        border-radius: 10px !important;
        color: #30264A !important;
    }

    [data-testid="stSlider"] {
        padding-top: 5px;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        border: 1px solid #EAE6F3;
        border-radius: 13px;
        overflow: hidden;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #EAE6F3;
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 9px 9px 0 0;
        color: #77718E;
        padding: 10px 15px;
    }

    .stTabs [aria-selected="true"] {
        color: #7954D6 !important;
        border-bottom-color: #7954D6 !important;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: #EAE6F3;
        margin: 25px 0;
    }

    .footer {
        border-top: 1px solid #EAE6F3;
        padding-top: 19px;
        margin-top: 35px;
        color: #9690A8;
        font-size: 11px;
        text-align: center;
        letter-spacing: 0.3px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1rem 1rem 2rem;
        }

        .hero {
            padding: 25px 21px;
        }

        .hero h1 {
            font-size: 29px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. LOAD MODEL, SCALER, FEATURES AND DATA
# ============================================================

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    features = joblib.load(MODEL_DIR / "features.pkl")
    return model, scaler, features


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    model, scaler, features = load_artifacts()
    df = load_data()

except FileNotFoundError:
    st.error(
        "A required file is missing. Check that the dataset and all "
        "three model artifacts exist in their expected folders."
    )
    st.stop()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


required_columns = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
]

missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    st.error(f"Missing required dataset columns: {missing_columns}")
    st.stop()

if not all(feature in df.columns for feature in features):
    st.error("The saved model features do not match the dataset columns.")
    st.stop()

if df[features].isnull().any().any():
    st.error("The clustering features contain missing values.")
    st.stop()

if not np.isfinite(df[features].to_numpy(dtype=float)).all():
    st.error("The clustering features contain non-finite values.")
    st.stop()

df = df.copy()
df["Cluster"] = model.predict(scaler.transform(df[features]))


# ============================================================
# 5. COLORS AND CHART THEME
# ============================================================

PALETTE = [
    "#7954D6",
    "#E59AB9",
    "#53A9A1",
    "#E8AD63",
    "#6489D9",
    "#D77A70",
    "#9B8AC4",
    "#75B58C",
]

CLUSTERS = sorted(df["Cluster"].unique().tolist())

CLUSTER_COLORS = {
    cluster: PALETTE[i % len(PALETTE)]
    for i, cluster in enumerate(CLUSTERS)
}


def style_axis(ax):
    ax.set_facecolor("#FFFFFF")
    ax.figure.set_facecolor("#FFFFFF")
    ax.tick_params(colors="#77718E", labelsize=9)
    ax.xaxis.label.set_color("#77718E")
    ax.yaxis.label.set_color("#77718E")
    ax.title.set_color("#30264A")
    ax.title.set_fontweight("bold")
    ax.grid(axis="y", color="#F0EDF6", linewidth=0.8)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)


def style_figure(fig):
    fig.patch.set_facecolor("#FFFFFF")
    fig.tight_layout(pad=2)


# ============================================================
# 6. CALCULATE CUSTOMER PROFILES
# ============================================================

cluster_summary = (
    df.groupby("Cluster")
    .agg(
        Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean"),
    )
    .round(2)
)

cluster_summary["Customer_Share_%"] = (
    cluster_summary["Customers"] / len(df) * 100
).round(2)

income_median = df["Annual Income (k$)"].median()
spending_median = df["Spending Score (1-100)"].median()


def segment_name(cluster_id):
    row = cluster_summary.loc[cluster_id]

    income = (
        "Higher income"
        if row["Average_Income"] >= income_median
        else "Lower income"
    )

    spending = (
        "Higher spending"
        if row["Average_Spending"] >= spending_median
        else "Lower spending"
    )

    return f"{income} · {spending}"


def segment_description(cluster_id):
    row = cluster_summary.loc[cluster_id]
    income = row["Average_Income"]
    spending = row["Average_Spending"]

    if income >= income_median and spending >= spending_median:
        return "Potential high-value audience"
    if income >= income_median and spending < spending_median:
        return "Potential audience for engagement"
    if income < income_median and spending >= spending_median:
        return "Potential audience for value offers"
    return "Potential budget-focused audience"


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">✦</div>
            <div>
                <div class="brand-name">aura</div>
                <div class="brand-caption">Customer Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-label">WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Customer Segments",
            "Explore Customers",
            "Predict Segment",
        ],
        label_visibility="collapsed",
        format_func=lambda x: {
            "Overview": "⌂  Overview",
            "Customer Segments": "◈  Customer Segments",
            "Explore Customers": "◎  Explore Customers",
            "Predict Segment": "✧  Predict Segment",
        }[x],
    )

    st.divider()

    st.markdown(
        '<div class="section-label">MODEL INFORMATION</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**K-Means Clustering**")
    st.caption(f"{len(CLUSTERS)} customer segments")
    st.caption(f"{len(df):,} customer records")

    st.divider()

    st.markdown(
        """
        <div style="
            background:#F3EEFF;
            border:1px solid #E6DBFF;
            padding:14px;
            border-radius:13px;
        ">
            <div style="font-weight:700;color:#6042AE;font-size:12px;">
                BUILT FOR DISCOVERY
            </div>
            <div style="font-size:11px;color:#81739F;margin-top:6px;">
                Turning customer data into understandable segments.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 8. GLOBAL PAGE HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">✦ &nbsp; AURA CUSTOMER INTELLIGENCE</div>
        <h1>Understand your customers.<br>Discover new possibilities.</h1>
        <p>
            Explore customer behavior, uncover meaningful segments,
            and turn purchasing patterns into actionable business insights
            with unsupervised machine learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 9. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.markdown(
        '<div class="section-label">YOUR BUSINESS AT A GLANCE</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">Customer overview</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'A snapshot of the customer dataset and its learned segments.'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total customers", f"{len(df):,}")
    c2.metric("Discovered segments", len(CLUSTERS))
    c3.metric(
        "Average annual income",
        f"${df['Annual Income (k$)'].mean():.1f}k",
    )
    c4.metric(
        "Average spending score",
        f"{df['Spending Score (1-100)'].mean():.1f}/100",
    )

    st.write("")

    left, right = st.columns([1.25, 1])

    with left:
        st.markdown(
            '<div class="section-heading">Income & spending map</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-description">'
            'Each point represents a customer, colored by segment.'
            '</div>',
            unsafe_allow_html=True,
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        for cluster in CLUSTERS:
            subset = df[df["Cluster"] == cluster]

            ax.scatter(
                subset["Annual Income (k$)"],
                subset["Spending Score (1-100)"],
                color=CLUSTER_COLORS[cluster],
                label=f"Segment {cluster}",
                s=43,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.5,
            )

        centers = scaler.inverse_transform(model.cluster_centers_)

        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            marker="X",
            s=180,
            color="#30264A",
            edgecolors="white",
            linewidths=1.5,
            label="Centers",
            zorder=5,
        )

        ax.set_xlabel("Annual income (thousands of dollars)")
        ax.set_ylabel("Spending score (1–100)")
        ax.set_title("Customer distribution", loc="left", pad=14)
        style_axis(ax)
        ax.legend(
            frameon=False,
            fontsize=8,
            ncol=2,
            loc="best",
        )
        style_figure(fig)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown(
            '<div class="section-heading">Segment distribution</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-description">'
            'How customers are distributed across the clusters.'
            '</div>',
            unsafe_allow_html=True,
        )

        counts = df["Cluster"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(7, 5))

        bars = ax.bar(
            [f"Segment {c}" for c in counts.index],
            counts.values,
            color=[CLUSTER_COLORS[c] for c in counts.index],
            width=0.65,
            edgecolor="white",
            linewidth=1.5,
        )

        ax.set_title("Customers per segment", loc="left", pad=14)
        ax.set_ylabel("Number of customers")
        ax.tick_params(axis="x", rotation=25)

        style_axis(ax)

        for bar, count in zip(bars, counts.values):
            ax.annotate(
                str(count),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=9,
                color="#4C4564",
                xytext=(0, 4),
                textcoords="offset points",
            )

        style_figure(fig)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()

    st.markdown(
        '<div class="section-heading">Your customer segments</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        'A quick profile of each group discovered by the model.'
        '</div>',
        unsafe_allow_html=True,
    )

    card_columns = st.columns(min(len(CLUSTERS), 3))

    for i, cluster in enumerate(CLUSTERS):
        row = cluster_summary.loc[cluster]
        with card_columns[i % len(card_columns)]:
            st.markdown(
                f"""
                <div style="
                    background:#FFFFFF;
                    border:1px solid #EAE6F3;
                    border-top:4px solid {CLUSTER_COLORS[cluster]};
                    border-radius:15px;
                    padding:18px;
                    margin-bottom:12px;
                ">
                    <div style="font-size:10px;color:#89839E;
                                font-weight:800;letter-spacing:1.3px;">
                        CUSTOMER SEGMENT {cluster}
                    </div>
                    <div style="font-size:18px;font-weight:800;
                                color:#30264A;margin:9px 0;">
                        {segment_name(cluster)}
                    </div>
                    <div style="font-size:12px;color:#77718E;line-height:1.9;">
                        {int(row['Customers'])} customers
                        &nbsp;·&nbsp; {row['Customer_Share_%']:.1f}% of data
                        <br>
                        Avg. income: ${row['Average_Income']:.1f}k
                        <br>
                        Avg. spending: {row['Average_Spending']:.1f}/100
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "Income is measured in thousands of dollars in the source dataset. "
        "Segment descriptions are relative to this dataset, not universal "
        "customer categories."
    )


# ============================================================
# 10. CUSTOMER SEGMENTS PAGE
# ============================================================

elif page == "Customer Segments":

    st.markdown(
        '<div class="section-label">CLUSTER ANALYSIS</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-heading">Explore the segments</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        'Compare customer groups by income, spending behavior, and size.'
        '</div>',
        unsafe_allow_html=True,
    )

    selected_clusters = st.multiselect(
        "Choose segments to display",
        options=CLUSTERS,
        default=CLUSTERS,
        format_func=lambda c: f"Segment {c} — {segment_name(c)}",
    )

    filtered = df[df["Cluster"].isin(selected_clusters)]

    if filtered.empty:
        st.info("Select at least one segment to see the visualizations.")
    else:
        left, right = st.columns([1.4, 1])

        with left:
            fig, ax = plt.subplots(figsize=(9, 6))

            for cluster in selected_clusters:
                subset = filtered[filtered["Cluster"] == cluster]

                ax.scatter(
                    subset["Annual Income (k$)"],
                    subset["Spending Score (1-100)"],
                    color=CLUSTER_COLORS[cluster],
                    label=f"Segment {cluster}",
                    s=68,
                    alpha=0.8,
                    edgecolors="white",
                    linewidths=0.6,
                )

            centers = scaler.inverse_transform(model.cluster_centers_)

            for cluster in selected_clusters:
                center = centers[cluster]

                ax.scatter(
                    center[0],
                    center[1],
                    marker="X",
                    s=220,
                    color=CLUSTER_COLORS[cluster],
                    edgecolors="#30264A",
                    linewidths=1,
                    zorder=5,
                )

            ax.set_title("Customer cluster map", loc="left", pad=15)
            ax.set_xlabel("Annual income (thousands of dollars)")
            ax.set_ylabel("Spending score (1–100)")
            style_axis(ax)
            ax.legend(frameon=False)
            style_figure(fig)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right:
            st.markdown("#### Segment characteristics")

            for cluster in selected_clusters:
                row = cluster_summary.loc[cluster]

                st.markdown(
                    f"""
                    <div style="
                        background:white;
                        border:1px solid #EAE6F3;
                        border-left:4px solid {CLUSTER_COLORS[cluster]};
                        border-radius:12px;
                        padding:14px;
                        margin-bottom:12px;
                    ">
                        <div style="font-weight:800;color:#30264A;">
                            Segment {cluster}
                        </div>
                        <div style="font-size:12px;color:#77718E;
                                    margin:5px 0 10px;">
                            {segment_name(cluster)}
                        </div>
                        <div style="font-size:12px;color:#55506C;
                                    line-height:1.9;">
                            Customers: <b>{int(row['Customers'])}</b>
                            &nbsp;·&nbsp; {row['Customer_Share_%']:.1f}%
                            <br>
                            Average age: <b>{row['Average_Age']:.1f}</b>
                            <br>
                            Average income: <b>${row['Average_Income']:.1f}k</b>
                            <br>
                            Average spending: <b>{row['Average_Spending']:.1f}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()

        st.markdown("#### Compare segment averages")

        if selected_clusters:
            compare = cluster_summary.loc[selected_clusters]

            fig, ax = plt.subplots(figsize=(10, 4.5))

            x = np.arange(len(compare))
            width = 0.34

            ax.bar(
                x - width / 2,
                compare["Average_Income"],
                width,
                label="Income ($k)",
                color="#8D72DE",
            )

            ax.bar(
                x + width / 2,
                compare["Average_Spending"],
                width,
                label="Spending score",
                color="#E5A2BE",
            )

            ax.set_xticks(x)
            ax.set_xticklabels([f"Segment {c}" for c in compare.index])
            ax.set_title("Average values by segment", loc="left", pad=14)
            ax.set_ylabel("Value in original feature units")
            style_axis(ax)
            ax.legend(frameon=False, ncol=2)
            style_figure(fig)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.markdown("#### Full segment statistics")

    summary_display = cluster_summary.copy()
    summary_display.index = [
        f"Segment {c}" for c in summary_display.index
    ]
    summary_display.index.name = "Customer segment"

    st.dataframe(
        summary_display,
        use_container_width=True,
    )


# ============================================================
# 11. EXPLORE CUSTOMERS PAGE
# ============================================================

elif page == "Explore Customers":

    st.markdown(
        '<div class="section-label">DATA EXPLORER</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-heading">Explore your customers</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        'Filter the customer dataset and inspect individual records.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("#### Refine your search")

        c1, c2 = st.columns(2)

        income_min = float(df["Annual Income (k$)"].min())
        income_max = float(df["Annual Income (k$)"].max())

        spending_min = int(df["Spending Score (1-100)"].min())
        spending_max = int(df["Spending Score (1-100)"].max())

        with c1:
            income_range = st.slider(
                "Annual income range ($k)",
                min_value=income_min,
                max_value=income_max,
                value=(income_min, income_max),
                step=1.0,
            )

            age_min = int(df["Age"].min())
            age_max = int(df["Age"].max())

            age_range = st.slider(
                "Customer age range",
                min_value=age_min,
                max_value=age_max,
                value=(age_min, age_max),
            )

        with c2:
            spending_range = st.slider(
                "Spending score range",
                min_value=spending_min,
                max_value=spending_max,
                value=(spending_min, spending_max),
            )

            gender_options = sorted(df["Gender"].dropna().unique().tolist())

            selected_genders = st.multiselect(
                "Gender",
                options=gender_options,
                default=gender_options,
            )

            selected_filter_clusters = st.multiselect(
                "Customer segments",
                options=CLUSTERS,
                default=CLUSTERS,
                format_func=lambda c: f"Segment {c}",
            )

    filtered_df = df[
        df["Annual Income (k$)"].between(*income_range)
        & df["Spending Score (1-100)"].between(*spending_range)
        & df["Age"].between(*age_range)
        & df["Gender"].isin(selected_genders)
        & df["Cluster"].isin(selected_filter_clusters)
    ].copy()

    st.write("")

    c1, c2, c3 = st.columns(3)
    c1.metric("Matching customers", f"{len(filtered_df):,}")
    c2.metric(
        "Share of dataset",
        f"{len(filtered_df) / len(df) * 100:.1f}%",
    )
    c3.metric(
        "Segments represented",
        filtered_df["Cluster"].nunique(),
    )

    st.markdown("#### Customer records")

    display_columns = [
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
        "Cluster",
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    csv_data = filtered_df[display_columns].to_csv(index=False)

    st.download_button(
        "↓  Download filtered customer data",
        data=csv_data,
        file_name="aura_segmented_customers.csv",
        mime="text/csv",
        use_container_width=False,
    )

    if not filtered_df.empty:
        st.markdown("#### Spending patterns in your selection")

        fig, ax = plt.subplots(figsize=(10, 4.5))

        for cluster in sorted(filtered_df["Cluster"].unique()):
            subset = filtered_df[filtered_df["Cluster"] == cluster]

            ax.scatter(
                subset["Annual Income (k$)"],
                subset["Spending Score (1-100)"],
                color=CLUSTER_COLORS[cluster],
                label=f"Segment {cluster}",
                s=65,
                alpha=0.8,
                edgecolors="white",
                linewidths=0.6,
            )

        ax.set_xlabel("Annual income (thousands of dollars)")
        ax.set_ylabel("Spending score")
        ax.set_title("Filtered customer distribution", loc="left", pad=14)
        style_axis(ax)
        ax.legend(frameon=False)
        style_figure(fig)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ============================================================
# 12. PREDICT SEGMENT PAGE
# ============================================================

elif page == "Predict Segment":

    st.markdown(
        '<div class="section-label">INTERACTIVE PREDICTION</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-heading">Discover a customer segment</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        'Enter two customer characteristics to find the closest learned cluster.'
        '</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1.05], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Customer details")
            st.caption("Enter values in the same units as the training dataset.")

            income_low = max(
                0.0, float(df["Annual Income (k$)"].min())
            )
            income_high = float(df["Annual Income (k$)"].max())

            income_input = st.number_input(
                "Annual income ($ thousands)",
                min_value=0.0,
                max_value=max(1000.0, income_high * 2),
                value=float(df["Annual Income (k$)"].median()),
                step=1.0,
                help="For example, enter 60 for $60,000.",
            )

            spending_input = st.slider(
                "Spending score",
                min_value=1,
                max_value=100,
                value=int(df["Spending Score (1-100)"].median()),
                help="The dataset measures spending score on a scale of 1–100.",
            )

            predict_clicked = st.button(
                "✦  Discover customer segment",
                use_container_width=True,
            )

    with right:
        st.markdown(
            """
            <div style="
                background:linear-gradient(145deg,#F0E9FF,#FFFFFF 65%,#EAF1FF);
                border:1px solid #E4DAFA;
                border-radius:19px;
                padding:25px;
                min-height:235px;
            ">
                <div style="
                    color:#7954D6;font-size:10px;font-weight:800;
                    letter-spacing:1.8px;
                ">HOW IT WORKS</div>
                <div style="
                    font-family:'Plus Jakarta Sans',sans-serif;
                    font-size:23px;font-weight:800;color:#30264A;
                    margin:13px 0;
                ">A closer look at customer behavior.</div>
                <div style="
                    color:#77718E;font-size:13px;line-height:1.9;
                ">
                    01 &nbsp; Standardize the customer's input.<br>
                    02 &nbsp; Find the nearest learned cluster.<br>
                    03 &nbsp; Explore the segment's average profile.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        st.markdown(
            """
            <div style="
                background:white;border:1px solid #EAE6F3;
                border-radius:15px;padding:17px;
            ">
                <div style="font-weight:800;color:#30264A;margin-bottom:7px;">
                    What this prediction means
                </div>
                <div style="font-size:12px;color:#77718E;line-height:1.8;">
                    The model assigns the customer to a cluster learned from
                    historical income and spending-score patterns. It does not
                    forecast purchases, income, or profitability.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if predict_clicked:
        new_customer = pd.DataFrame(
            [[income_input, spending_input]],
            columns=features,
        )

        scaled_customer = scaler.transform(new_customer)
        predicted_cluster = int(model.predict(scaled_customer)[0])
        profile = cluster_summary.loc[predicted_cluster]

        st.write("")
        st.divider()

        st.markdown(
            '<div class="section-label">PREDICTION RESULT</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div style="
                background:linear-gradient(110deg,#F0E9FF,#FFFFFF);
                border:1px solid #DFD2FA;
                border-left:5px solid {CLUSTER_COLORS[predicted_cluster]};
                border-radius:17px;
                padding:24px;
            ">
                <div style="font-size:11px;color:#82759E;
                            font-weight:800;letter-spacing:1.5px;">
                    ASSIGNED CUSTOMER SEGMENT
                </div>
                <div style="font-family:'Plus Jakarta Sans',sans-serif;
                            font-size:30px;font-weight:800;color:#30264A;
                            margin:8px 0;">
                    Segment {predicted_cluster}
                </div>
                <div style="font-size:14px;color:#7954D6;font-weight:700;">
                    {segment_name(predicted_cluster)}
                </div>
                <div style="font-size:12px;color:#77718E;margin-top:9px;">
                    {segment_description(predicted_cluster)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Customers in segment",
            f"{int(profile['Customers']):,}",
        )

        c2.metric(
            "Average annual income",
            f"${profile['Average_Income']:.1f}k",
        )

        c3.metric(
            "Average spending score",
            f"{profile['Average_Spending']:.1f}/100",
        )

        st.markdown("#### Where does this customer sit?")

        fig, ax = plt.subplots(figsize=(10, 5))

        for cluster in CLUSTERS:
            subset = df[df["Cluster"] == cluster]

            ax.scatter(
                subset["Annual Income (k$)"],
                subset["Spending Score (1-100)"],
                color=CLUSTER_COLORS[cluster],
                label=f"Segment {cluster}",
                alpha=0.55,
                s=48,
                edgecolors="white",
                linewidths=0.4,
            )

        ax.scatter(
            income_input,
            spending_input,
            marker="*",
            s=430,
            color="#30264A",
            edgecolors="white",
            linewidths=1.5,
            label="Your customer",
            zorder=10,
        )

        ax.set_xlabel("Annual income (thousands of dollars)")
        ax.set_ylabel("Spending score (1–100)")
        ax.set_title("Customer position in the learned clusters",
                     loc="left", pad=14)

        style_axis(ax)
        ax.legend(frameon=False, ncol=2)
        style_figure(fig)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.caption(
            "Segment IDs are arbitrary cluster labels. Profiles are "
            "descriptive summaries, not guarantees of future behavior."
        )


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <b style="color:#7954D6;">AURA</b>
        &nbsp; · &nbsp; CUSTOMER INTELLIGENCE
        &nbsp; · &nbsp; BUILT WITH PYTHON, SCIKIT-LEARN & STREAMLIT
        <br><br>
        An educational machine learning project exploring customer segmentation.
    </div>
    """,
    unsafe_allow_html=True,
)
