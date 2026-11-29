"""
Bank Churn Analytics: Streamlit dashboard
Keep these files in one folder: app.py, churn2.csv, churn_model.pkl, model_columns.pkl
Run: streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ------------------------------------------------------------------ Page config
st.set_page_config(page_title="Bank Churn Analytics", page_icon="🏦", layout="wide")

# ------------------------------------------------------------------ Colour palette (soft purple / pink / teal)
PURPLE, PURPLE_LIGHT, PINK, TEAL, AMBER, BLUE = "#7B61FF", "#C4B5FD", "#F46A8E", "#2EC4A0", "#F6B44B", "#3B8BEB"
BG, CARD, GRID, MUTED, TEXT, TITLE = "#F5F6FB", "#FFFFFF", "#ECEEF5", "#9097AE", "#3A4060", "#262B45"
FONT = "'Poppins', 'Segoe UI', system-ui, -apple-system, sans-serif"

# Shared light template for all charts
pio.templates["soft"] = go.layout.Template(pio.templates["plotly_white"])
pio.templates["soft"].layout.update(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, family=FONT, size=13),
    title=dict(font=dict(size=16, color=TITLE)),
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(size=12, color=MUTED)),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(size=12, color=MUTED)),
    hoverlabel=dict(bgcolor="white", font=dict(color=TEXT, family=FONT, size=13), bordercolor=GRID),
    colorway=[PURPLE, PINK, TEAL, AMBER, BLUE])
TEMPLATE = "soft"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="css"], button, input, textarea, select {{font-family: {FONT};}}
.stApp {{background: {BG}; color: {TEXT};}}
.block-container {{padding-top: 1.2rem; max-width: 1500px;}}
h1, h2, h3 {{color: {TITLE} !important; font-weight: 600 !important; font-family: {FONT} !important;}}
.stApp p, .stApp li {{font-size: 1rem;}}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{background: {CARD}; border-right: 1px solid {GRID};}}
section[data-testid="stSidebar"] :is(p, h1, h2, h3, label) {{color: {TEXT};}}
section[data-testid="stSidebar"] h1 {{font-size: 1.45rem !important; color: {TITLE} !important;}}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{font-size: 1.1rem !important;}}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
    font-size: 0.82rem !important; font-weight: 600; color: {MUTED} !important;
    text-transform: uppercase; letter-spacing: .06em;}}
section[data-testid="stSidebar"] [role="radiogroup"] label p {{font-size: 1.02rem !important; font-weight: 500;}}
section[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="select"] span {{
    color: #FFFFFF; font-size: 0.92rem; font-weight: 500;}}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{font-size: 0.92rem; color: {MUTED};}}

/* ---------- Cards ---------- */
div[class*="st-key-card"] {{
    background: {CARD}; border: none !important; border-radius: 8px;
    box-shadow: 0 1px 3px rgba(38, 43, 69, 0.05), 0 6px 18px rgba(38, 43, 69, 0.04);
}}
div[data-testid="stMetric"] {{
    background: {CARD}; border-radius: 8px; padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(38, 43, 69, 0.05), 0 6px 18px rgba(38, 43, 69, 0.04);
}}
div[data-testid="stMetricLabel"] p {{color: {MUTED}; font-size: 0.88rem; font-weight: 500;}}
div[data-testid="stMetricValue"] * {{color: {TITLE}; font-weight: 600; font-size: 1.75rem !important;}}
[data-testid="stWidgetLabel"] p {{font-size: 0.95rem; font-weight: 500; color: {TEXT};}}
.stButton button {{background: {PURPLE}; color: white; border: none; border-radius: 6px;
    padding: 0.45rem 1.4rem; font-weight: 500;}}
.stButton button:hover {{background: #6A4FF0; color: white;}}
.stButton button p {{color: white !important;}}
div[class*="st-key-cta"] {{align-items: center;}}

/* ---------- Page header ---------- */
.crumb {{font-size: 0.95rem; color: {MUTED}; margin-top: -6px; margin-bottom: 10px;}}
.crumb b {{color: {PURPLE}; font-weight: 500;}}

/* ---------- KPI cards ---------- */
.kpi-value {{font-size: 1.55rem; font-weight: 600; color: {TITLE}; line-height: 1.2; margin-top: 4px;}}
.kpi-label {{font-size: 0.85rem; color: {MUTED};}}
.kpi-delta {{font-size: 0.78rem; font-weight: 500;}}
.up {{color: {PINK};}} .down {{color: {TEAL};}} .flat {{color: {MUTED};}}

.card-title {{font-size: 1.08rem; font-weight: 600; color: {TITLE}; margin-bottom: 2px;}}
.card-sub {{font-size: 0.85rem; color: {MUTED}; margin-bottom: 6px;}}
.big-num {{font-size: 1.8rem; font-weight: 600; color: {TITLE}; margin-top: 4px;}}

/* ---------- Country list under the map ---------- */
.crow {{display: grid; grid-template-columns: 1.4fr 1fr 1fr; align-items: center;
        padding: 10px 2px 4px 2px; font-size: 0.98rem;}}
.crow .name {{font-weight: 600; color: {TITLE};}}
.crow .num {{color: {TEXT};}}
.crow .pct {{text-align: right; font-weight: 500; color: {TEXT};}}
.cbar {{height: 3px; border-radius: 3px; background: {PURPLE};}}
.cbar-track {{height: 3px; border-radius: 3px; background: {GRID}; margin-bottom: 4px;}}

/* ---------- Legend row under charts ---------- */
.leg {{display: flex; justify-content: space-around; text-align: center; margin-top: 4px;}}
.leg .dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px;}}
.leg .lbl {{font-size: 0.88rem; color: {MUTED};}}
.leg .val {{font-size: 1.15rem; font-weight: 600; color: {TITLE};}}

/* ---------- Call-to-action cards ---------- */
.cta {{text-align: center; padding-top: 8px;}}
.cta .icon {{font-size: 1.8rem;}}
.cta .num {{font-size: 1.3rem; font-weight: 600; color: {TITLE}; margin-top: 4px;}}
.cta .txt {{font-size: 0.92rem; color: {MUTED}; margin-bottom: 4px;}}

/* ---------- Segments & notes ---------- */
.seg {{display:flex; align-items:center; gap:12px; padding:9px 2px; border-bottom:1px solid {GRID};}}
.seg-val {{min-width:64px; text-align:center; font-weight:600; font-size:1.05rem; color:white;
          border-radius:6px; padding:5px 0;}}
.seg-name {{color:{TITLE}; font-size:0.95rem; line-height:1.25; font-weight:500;}}
.seg-name small {{color:{MUTED}; font-weight:400;}}
.note {{background:#FFF8EC; border-left:3px solid {AMBER}; padding:8px 12px;
        border-radius:6px; color:#7A5A1E; font-size:0.88rem; margin-top:10px;}}
</style>
""", unsafe_allow_html=True)

_card_id = [0]


def card():
    """White card: the key starts with "card" so the CSS can target it."""
    _card_id[0] += 1
    return st.container(border=True, key=f"card_{_card_id[0]}")


ISO = {"France": "FRA", "Germany": "DEU", "Spain": "ESP"}
CENTERS = {"France": (46.6, 2.4), "Germany": (51.2, 10.4), "Spain": (40.2, -3.7)}

SEGMENTS = [   # (name, filter function): findings from the EDA
    ("Age 51–60, inactive", lambda d: (d["Age"].between(51, 60)) & (d["IsActiveMember"] == 0)),
    ("Age 61+, inactive", lambda d: (d["Age"] > 60) & (d["IsActiveMember"] == 0)),
    ("3–4 products", lambda d: d["NumOfProducts"] >= 3),
    ("Germany, inactive", lambda d: (d["Geography"] == "Germany") & (d["IsActiveMember"] == 0)),
]
NO_BAR = {"displayModeBar": False}


def hex_to_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {a})"


# ------------------------------------------------------------------ Chart helpers
def sparkline(series, color, height=60):
    fig = go.Figure(go.Scatter(y=series.values, mode="lines", line=dict(color=color, width=2.5, shape="spline"),
                               hoverinfo="skip"))
    fig.update_layout(template=TEMPLATE, height=height, margin=dict(l=0, r=0, t=8, b=8), showlegend=False,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def ring_gauge(value, label, color, n_dots=48, height=200, dot=9, show_label=True):
    """Dotted ring gauge: dots up to the value are coloured."""
    theta = np.linspace(0, 360, n_dots, endpoint=False)
    lit = theta < value * 360
    fig = go.Figure(go.Scatterpolar(
        r=[1] * n_dots, theta=theta, mode="markers", hoverinfo="skip",
        marker=dict(size=dot, color=[color if x else "#D3D7E5" for x in lit])))
    notes = []
    if show_label:
        notes = [dict(text=f"<b>{value * 100:.1f}%</b>", x=0.5, y=0.55, showarrow=False,
                      font=dict(size=24 if height >= 180 else 15, color=TITLE)),
                 dict(text=label, x=0.5, y=0.36, showarrow=False, font=dict(size=12 if height >= 180 else 11,
                                                                               color=color))]
    fig.update_layout(
        template=TEMPLATE, height=height, margin=dict(l=6, r=6, t=6, b=6), showlegend=False,
        polar=dict(bgcolor="rgba(0,0,0,0)", angularaxis=dict(visible=False, rotation=90, direction="clockwise"),
                   radialaxis=dict(visible=False, range=[0, 1.12])),
        annotations=notes)
    return fig


def dual_ring(items, height=150, n_dots=34, dot=7):
    """Two dotted rings side by side in one figure, so they always fit the card width."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "polar"}, {"type": "polar"}]], horizontal_spacing=0.12)
    theta = np.linspace(0, 360, n_dots, endpoint=False)
    notes = []
    for i, (value, label, color) in enumerate(items, start=1):
        fig.add_trace(go.Scatterpolar(r=[1] * n_dots, theta=theta, mode="markers", hoverinfo="skip",
                                      marker=dict(size=dot, color=[color if t < value * 360 else "#D3D7E5"
                                                                   for t in theta])), row=1, col=i)
        dom = (fig.layout.polar if i == 1 else fig.layout.polar2).domain.x
        x = (dom[0] + dom[1]) / 2   # centre of this ring
        notes += [dict(text=f"<b>{value * 100:.1f}%</b>", x=x, y=0.56, xref="paper", yref="paper", xanchor="center",
                       showarrow=False, font=dict(size=15, color=TITLE)),
                  dict(text=label, x=x, y=0.38, xref="paper", yref="paper", xanchor="center", showarrow=False,
                       font=dict(size=11, color=color))]
    style = dict(bgcolor="rgba(0,0,0,0)", angularaxis=dict(visible=False, rotation=90, direction="clockwise"),
                 radialaxis=dict(visible=False, range=[0, 1.12]))
    fig.update_polars(**style)
    fig.update_layout(template=TEMPLATE, height=height, margin=dict(l=4, r=4, t=4, b=4), showlegend=False,
                      annotations=notes)
    return fig


def churn_map(geo):
    fig = go.Figure()
    fig.add_trace(go.Choropleth(
        locations=geo["iso"], z=geo["churn"], colorscale=[[0, "#E4DDFF"], [0.5, PURPLE_LIGHT], [1, PURPLE]],
        zmin=0.1, zmax=0.35, marker_line_color="white", marker_line_width=1.5, showscale=False,
        customdata=np.stack([geo["Geography"], geo["n"], geo["left"], geo["lost"] / 1e6], axis=-1),
        hovertemplate="<b>%{customdata[0]}</b><br>Churn: %{z:.1%}<br>Customers: %{customdata[1]:,}"
                      "<br>Churned: %{customdata[2]:,}<br>Lost balance: €%{customdata[3]:.1f}M<extra></extra>"))
    fig.add_trace(go.Scattergeo(
        lat=geo["lat"], lon=geo["lon"], mode="text", text=[f"<b>{c:.0%}</b>" for c in geo["churn"]],
        textfont=dict(size=16, color=TITLE), hoverinfo="skip"))
    fig.update_geos(scope="europe", projection_type="natural earth", center=dict(lat=46, lon=4),
                    projection_scale=3.2, bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#ECEEF4",
                    showcountries=True, countrycolor="white", showocean=True, oceancolor="rgba(0,0,0,0)",
                    showcoastlines=False, showframe=False, showlakes=False)
    fig.update_layout(template=TEMPLATE, height=270, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def age_lines(data):
    """Smooth area lines: churn by 5-year age band for inactive, all and active customers."""
    edges = list(range(17, 72, 5)) + [100]
    labels = [f"{e + 1}" for e in edges[:-1]]                    # band start age, e.g. "18" = 18–22
    full = {f"{e + 1}": (f"{e + 1}–{e + 5}" if e < edges[-2] else f"{e + 1}+") for e in edges[:-1]}
    band = pd.cut(data["Age"], bins=edges, labels=labels)
    series = [("Inactive", data["IsActiveMember"] == 0, PINK),
              ("All customers", pd.Series(True, index=data.index), PURPLE),
              ("Active", data["IsActiveMember"] == 1, BLUE)]
    fig = go.Figure()
    for name, mask, color in series:
        g = data[mask].groupby(band[mask], observed=False)["Exited"].agg(["mean", "size"])
        g = g[g["size"] >= 10]
        fig.add_trace(go.Scatter(
            x=g.index.astype(str), y=g["mean"], name=name, mode="lines+markers",
            customdata=[full[i] for i in g.index.astype(str)],
            line=dict(color=color, width=2.5, shape="spline", smoothing=1.1),
            marker=dict(size=7, color=color, line=dict(color="white", width=1.5)),
            fill="tozeroy", fillcolor=hex_to_rgba(color, 0.07),
            hovertemplate=f"{name}<br>Age %{{customdata}}: %{{y:.0%}}<extra></extra>"))
    fig.update_layout(template=TEMPLATE, height=300, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                      yaxis_tickformat=".0%", yaxis_rangemode="tozero",
                      xaxis=dict(title=dict(text="Age (start of 5-year band)", font=dict(size=12, color=MUTED)),
                                 tickangle=0))
    return fig


def product_bars(data, col):
    g = data.groupby(col).agg(churn=("Exited", "mean"), n=("Exited", "size")).reset_index()
    colors = [TEAL if v < 0.15 else (PURPLE if v < 0.5 else PINK) for v in g["churn"]]
    fig = go.Figure(go.Bar(
        y=g[col].map(lambda v: f"{v} product" + ("" if v == 1 else "s")), x=g["churn"], orientation="h",
        text=[f"{v:.0%}" for v in g["churn"]], textposition="outside",
        marker=dict(color=colors, cornerradius=6),
        customdata=g["n"], hovertemplate="%{y}<br>Churn: %{x:.1%}<br>n=%{customdata}<extra></extra>"))
    fig.add_vline(x=df["Exited"].mean(), line_dash="dot", line_color=MUTED,
                  annotation_text="average", annotation_font_color=MUTED)
    fig.update_layout(template=TEMPLATE, height=280, margin=dict(l=0, r=10, t=24, b=0),
                      xaxis_tickformat=".0%", xaxis_range=[0, 1.15], yaxis=dict(autorange="reversed"),
                      bargap=0.4)
    return fig


def active_vs_inactive(data):
    g = data.groupby(["AgeGroup", "IsActiveMember"], observed=True)["Exited"].mean().unstack()
    fig = go.Figure()
    for val, name, color in [(0, "Inactive", PINK), (1, "Active", TEAL)]:
        if val in g:
            fig.add_trace(go.Bar(x=g.index.astype(str), y=g[val], name=name,
                                 marker=dict(color=color, cornerradius=5),
                                 text=[f"{v:.0%}" for v in g[val]], textposition="outside"))
    fig.update_layout(template=TEMPLATE, height=280, margin=dict(l=0, r=0, t=24, b=0), barmode="group",
                      yaxis_tickformat=".0%", yaxis_range=[0, 1.05], bargap=0.3,
                      legend=dict(orientation="h", y=1.14, x=0))
    return fig


# ------------------------------------------------------------------ Data and model
@st.cache_data
def load_data():
    data = pd.read_csv("churn2.csv")
    data["HasBalance"] = (data["Balance"] > 0).astype(int)
    data["AgeGroup"] = pd.cut(data["Age"], bins=[17, 30, 40, 50, 60, 100],
                              labels=["18–30", "31–40", "41–50", "51–60", "61+"])
    data["Status"] = data["Exited"].map({0: "Stayed", 1: "Churned"})
    return data


@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl"), joblib.load("model_columns.pkl")


def prepare_features(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Same preparation as in the notebook: Gender → 0/1, Geography → one-hot."""
    X = data.copy()
    X["HasBalance"] = (X["Balance"] > 0).astype(int)
    X["Gender"] = (X["Gender"] == "Male").astype(int)
    X = pd.get_dummies(X, columns=["Geography"], dtype=int)
    return X.reindex(columns=columns, fill_value=0)   # column order must match the model


df = load_data()
model, model_columns = load_model()
df["Risk"] = model.predict_proba(prepare_features(df, model_columns))[:, 1]


def risk_level(p):
    return "High" if p >= 0.7 else ("Medium" if p >= 0.4 else "Low")


df["RiskLevel"] = df["Risk"].apply(risk_level)

# ------------------------------------------------------------------ Sidebar
PAGES = ["📊 Overview", "🔍 Segment analysis", "⚠️ Risk list", "🧪 What-if simulator", "🤖 Model"]


def go_to(target):
    st.session_state["page"] = target


st.sidebar.title("🏦 Churn Analytics")
page = st.sidebar.radio("Main", PAGES, key="page")
st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
countries = st.sidebar.multiselect("Country", sorted(df["Geography"].unique()),
                                   default=sorted(df["Geography"].unique()))
genders = st.sidebar.multiselect("Gender", ["Male", "Female"], default=["Male", "Female"])
age_range = st.sidebar.slider("Age", 18, 92, (18, 92))
active = st.sidebar.selectbox("Activity", ["All", "Active", "Inactive"])

f = df[df["Geography"].isin(countries) & df["Gender"].isin(genders) & df["Age"].between(*age_range)]
if active != "All":
    f = f[f["IsActiveMember"] == (1 if active == "Active" else 0)]

st.sidebar.caption(f"Selected customers: **{len(f):,}** / {len(df):,}")

if f.empty:
    st.warning("No customers match the selected filters.")
    st.stop()


def header(title, crumb):
    st.markdown(f"## {title}")
    st.markdown(f'<div class="crumb"><b>Home</b> / {crumb}</div>', unsafe_allow_html=True)


# ================================================================== 1. OVERVIEW
if page == "📊 Overview":
    header("Customer Churn Analytics", "Overview")

    left = f[f["Exited"] == 1]
    stay = f[f["Exited"] == 0]
    bank_rate = df["Exited"].mean()
    rate = f["Exited"].mean()
    high = stay[stay["RiskLevel"] == "High"]
    by_tenure = f.groupby("Tenure").agg(left=("Exited", "sum"), bal=("Balance", "sum"))

    def delta_html(diff_pp, higher_is_bad=True):
        if abs(diff_pp) < 0.05:
            return '<span class="kpi-delta flat">= bank average</span>'
        bad = (diff_pp > 0) == higher_is_bad
        arrow = "▲" if diff_pp > 0 else "▼"
        return f'<span class="kpi-delta {"up" if bad else "down"}">{arrow} {abs(diff_pp):.1f} pp vs. bank</span>'

    # ---------- KPI row: value on the left, mini visual on the right
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpis = [
        (k1, f"{rate:.2%}", "Churn rate", delta_html((rate - bank_rate) * 100), "ring", rate, PINK),
        (k2, f"{1 - rate:.2%}", "Retention rate", delta_html((bank_rate - rate) * 100, False), "ring",
         1 - rate, PURPLE),
        (k3, f"{len(left):,}", "Churned", '<span class="kpi-delta flat">trend by tenure</span>',
         "spark", by_tenure["left"], PINK),
        (k4, f"€{left['Balance'].sum() / 1e6:.1f}M", "Lost balance",
         '<span class="kpi-delta flat">trend by tenure</span>', "spark", by_tenure["bal"], AMBER),
    ]
    for col, value, label, delta, kind, data_, color in kpis:
        with col:
            with card():
                t, v = st.columns([1.25, 1], vertical_alignment="center")
                t.markdown(f'<div class="kpi-value">{value}</div><div class="kpi-label">{label}</div>{delta}',
                           unsafe_allow_html=True)
                with v:
                    fig = (ring_gauge(data_, label, color, n_dots=20, height=66, dot=6, show_label=False)
                           if kind == "ring" else sparkline(data_, color, height=64))
                    st.plotly_chart(fig, width="stretch", theme=None, config=NO_BAR, key=f"kpi_{label}")

    main, side = st.columns([2.15, 1], gap="medium")

    with main:
        # ---------- Customer health (dotted rings) | churn by age (smooth lines)
        a, b = st.columns([1.25, 1.6], gap="medium")
        with a:
            with card():
                st.markdown('<div class="card-title">Customer health</div>'
                            '<div class="card-sub">Churn, activity and model coverage</div>',
                            unsafe_allow_html=True)
                st.plotly_chart(ring_gauge(rate, "Churn rate", PINK, height=190), width="stretch",
                                theme=None, config=NO_BAR)
                st.plotly_chart(dual_ring([(f["IsActiveMember"].mean(), "Active", PURPLE),
                                           (0.73, "Model recall", TEAL)]),
                                width="stretch", theme=None, config=NO_BAR)
        with b:
            with card():
                st.markdown('<div class="card-title">Churn by age</div>'
                            '<div class="card-sub">Churn rate by 5-year age band · inactive vs. active customers</div>',
                            unsafe_allow_html=True)
                st.plotly_chart(age_lines(f), width="stretch", theme=None, config=NO_BAR)
                inactive_left = int(left["IsActiveMember"].eq(0).sum())
                active_left = int(left["IsActiveMember"].eq(1).sum())
                st.markdown(
                    f'<div class="leg">'
                    f'<div><span class="dot" style="background:{PINK}"></span><span class="lbl">Inactive churned</span>'
                    f'<div class="val">{inactive_left:,}</div></div>'
                    f'<div><span class="dot" style="background:{PURPLE}"></span><span class="lbl">All churned</span>'
                    f'<div class="val">{len(left):,}</div></div>'
                    f'<div><span class="dot" style="background:{BLUE}"></span><span class="lbl">Active churned</span>'
                    f'<div class="val">{active_left:,}</div></div></div>', unsafe_allow_html=True)

        # ---------- Call-to-action cards
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with card():
                st.markdown(f'<div class="cta"><div class="icon">⚠️</div><div class="num">{len(high):,} customers'
                            f'</div><div class="txt">are still with the bank but at high risk of churning</div></div>',
                            unsafe_allow_html=True)
                with st.container(key="cta_risk_wrap"):
                    st.button("View risk list", on_click=go_to, args=("⚠️ Risk list",), key="cta_risk")
        with c2:
            with card():
                st.markdown('<div class="cta"><div class="icon">🧪</div><div class="num">What-if simulator</div>'
                            '<div class="txt">see how activity, age or products change a customer\'s risk</div>'
                            '</div>', unsafe_allow_html=True)
                with st.container(key="cta_whatif_wrap"):
                    st.button("Try it", on_click=go_to, args=("🧪 What-if simulator",), key="cta_whatif")

    with side:
        # ---------- Map + country list
        with card():
            st.markdown('<div class="card-title">Churn by country</div>'
                        '<div class="card-sub">Colour intensity = churn rate</div>', unsafe_allow_html=True)
            geo = f.groupby("Geography").agg(n=("Exited", "size"), left=("Exited", "sum"),
                                             churn=("Exited", "mean"),
                                             lost=("Balance", lambda s: s[f.loc[s.index, "Exited"] == 1].sum()))
            geo = geo.reset_index().sort_values("left", ascending=False)
            geo["iso"] = geo["Geography"].map(ISO)
            geo["lat"] = geo["Geography"].map(lambda g: CENTERS[g][0])
            geo["lon"] = geo["Geography"].map(lambda g: CENTERS[g][1])
            st.plotly_chart(churn_map(geo), width="stretch", theme=None, config=NO_BAR)

            st.markdown(f'<div class="big-num">{len(left):,}</div>'
                        f'<div class="card-sub">Churned customers by country</div>', unsafe_allow_html=True)
            rows = ""
            for _, r in geo.iterrows():
                diff = (r["churn"] - bank_rate) * 100
                arrow = '<span class="up">▲</span>' if diff > 0.05 else '<span class="down">▼</span>'
                share = r["left"] / max(len(left), 1)
                rows += (f'<div class="crow"><span class="name">{r["Geography"]}</span>'
                         f'<span class="num">{int(r["left"]):,}</span>'
                         f'<span class="pct">{r["churn"]:.1%} {arrow}</span></div>'
                         f'<div class="cbar-track"><div class="cbar" style="width:{share * 100:.0f}%"></div></div>')
            st.markdown(rows, unsafe_allow_html=True)
            st.caption("Country · churned customers · churn rate (▲ above / ▼ below the bank average)")
            st.markdown('<div class="note">⚠️ The German data has no zero-balance customers. '
                        'Part of the gap may come from how the data was collected.</div>', unsafe_allow_html=True)

        # ---------- Riskiest segments
        with card():
            st.markdown('<div class="card-title">Riskiest segments</div>', unsafe_allow_html=True)
            for name, mask in SEGMENTS:
                part = f[mask(f)]
                if len(part) < 10:
                    continue
                seg_rate = part["Exited"].mean()
                color = PINK if seg_rate >= 0.5 else (AMBER if seg_rate >= 0.3 else PURPLE)
                st.markdown(
                    f'<div class="seg"><span class="seg-val" style="background:{color}">{seg_rate:.0%}</span>'
                    f'<span class="seg-name">{name}<br><small>{len(part):,} customers</small></span></div>',
                    unsafe_allow_html=True)

    # ---------- Bottom row: products | activity × age group
    a, b = st.columns([1, 1.6], gap="medium")
    with a:
        with card():
            st.markdown('<div class="card-title">Churn by number of products</div>', unsafe_allow_html=True)
            st.plotly_chart(product_bars(f, "NumOfProducts"), width="stretch", theme=None, config=NO_BAR)
    with b:
        with card():
            st.markdown('<div class="card-title">Inactive vs. active: churn by age group</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(active_vs_inactive(f), width="stretch", theme=None, config=NO_BAR)

# ================================================================== 2. SEGMENT ANALYSIS
elif page == "🔍 Segment analysis":
    header("Segment analysis", "Segment analysis")
    st.caption("How two variables together affect churn")

    options = {"Age group": "AgeGroup", "Country": "Geography", "Active member": "IsActiveMember",
               "Number of products": "NumOfProducts", "Gender": "Gender", "Has balance": "HasBalance",
               "Has credit card": "HasCrCard"}
    yes_no = {0: "No", 1: "Yes"}
    with card():
        a, b = st.columns(2)
        row = a.selectbox("Rows", list(options), index=0)
        col = b.selectbox("Columns", list(options), index=2)

        if row == col:
            st.info("Choose two different variables.")
        else:
            data = f.copy()
            for name in (row, col):   # show Yes/No instead of 0/1 for binary columns
                c = options[name]
                if c in ("IsActiveMember", "HasBalance", "HasCrCard"):
                    data[c] = data[c].map(yes_no)
            pv = data.pivot_table(index=options[row], columns=options[col], values="Exited",
                                  aggfunc="mean", observed=True)
            cnt = data.pivot_table(index=options[row], columns=options[col], values="Exited",
                                   aggfunc="size", observed=True)
            fig = go.Figure(go.Heatmap(
                z=pv.values, x=[str(c) for c in pv.columns], y=[str(i) for i in pv.index],
                colorscale=[[0, "#F3F0FF"], [0.5, PURPLE_LIGHT], [1, PURPLE]], zmin=0, zmax=1,
                text=[[f"{v:.0%}<br>n={int(n)}" if not np.isnan(v) else "" for v, n in zip(r1, r2)]
                      for r1, r2 in zip(pv.values, cnt.fillna(0).values)],
                texttemplate="%{text}", hovertemplate="%{y} × %{x}<br>Churn: %{z:.1%}<extra></extra>",
                colorbar=dict(tickformat=".0%")))
            fig.update_layout(template=TEMPLATE, height=480, xaxis_title=col, yaxis_title=row, margin=dict(t=20))
            st.plotly_chart(fig, width="stretch", theme=None)
            st.caption("Each cell shows the churn rate and the number of customers (n). "
                       "Treat cells with a small n with caution.")

    with card():
        st.markdown('<div class="card-title">Distribution: churned vs. stayed</div>', unsafe_allow_html=True)
        num = st.selectbox("Numeric column", ["Age", "Balance", "CreditScore", "EstimatedSalary", "Tenure"])
        fig = px.histogram(f, x=num, color="Status", barmode="overlay", nbins=40, opacity=0.75,
                           color_discrete_map={"Stayed": PURPLE_LIGHT, "Churned": PINK}, template=TEMPLATE)
        fig.update_layout(height=380, margin=dict(t=20), legend_title=None, yaxis_title="Customers")
        st.plotly_chart(fig, width="stretch", theme=None)

# ================================================================== 3. RISK LIST
elif page == "⚠️ Risk list":
    header("Customers at risk", "Risk list")
    st.caption("Current customers ranked by their probability of churning")

    stay = f[f["Exited"] == 0]
    c1, c2, c3 = st.columns(3)
    for c, lvl, icon in zip([c1, c2, c3], ["High", "Medium", "Low"], ["🔴", "🟠", "🟢"]):
        part = stay[stay["RiskLevel"] == lvl]
        with c:
            st.metric(f"{icon} {lvl} risk", f"{len(part):,} customers")
            st.caption(f"Balance held: **€{part['Balance'].sum() / 1e6:.1f}M**")

    with card():
        fig = px.histogram(stay, x="Risk", nbins=40, template=TEMPLATE, title="Risk score distribution")
        fig.update_traces(marker_color=PURPLE_LIGHT, marker_line_color="white", marker_line_width=1)
        fig.add_vline(x=0.7, line_dash="dot", line_color=PINK, annotation_text="High risk")
        fig.add_vline(x=0.4, line_dash="dot", line_color=AMBER, annotation_text="Medium risk")
        fig.update_layout(height=300, xaxis_tickformat=".0%", yaxis_title="Customers", margin=dict(t=50))
        st.plotly_chart(fig, width="stretch", theme=None)

    with card():
        top_n = st.slider("Customers to show", 10, 200, 50, step=10)
        cols = ["CustomerId", "Surname", "Age", "Geography", "IsActiveMember",
                "NumOfProducts", "Balance", "Risk", "RiskLevel"]
        table = stay.sort_values("Risk", ascending=False).head(top_n)[cols].copy()
        table["Risk"] = (table["Risk"] * 100).round(1)   # 0–100 scale
        st.dataframe(table, width="stretch", hide_index=True, column_config={
            "CustomerId": st.column_config.NumberColumn("Customer ID", format="%d"),
            "NumOfProducts": st.column_config.NumberColumn("Products"),
            "Risk": st.column_config.ProgressColumn("Risk", format="%.0f%%", min_value=0, max_value=100),
            "RiskLevel": st.column_config.TextColumn("Risk level"),
            "Balance": st.column_config.NumberColumn("Balance", format="€%.0f"),
            "IsActiveMember": st.column_config.CheckboxColumn("Active"),
        })
        st.download_button("⬇️ Download CSV", table.to_csv(index=False).encode("utf-8"),
                           "customers_at_risk.csv", "text/csv")
        st.caption("Note: risk scores are computed for all customers; scores for customers in the training "
                   "data may be slightly optimistic.")

# ================================================================== 4. WHAT-IF SIMULATOR
elif page == "🧪 What-if simulator":
    header("What-if simulator", "What-if simulator")
    st.caption("Change the customer profile and watch the churn probability update")

    a, b = st.columns([1, 1.2], gap="medium")
    with a:
        with card():
            st.markdown('<div class="card-title">Customer profile</div>', unsafe_allow_html=True)
            age = st.slider("Age", 18, 92, 55)
            geo = st.selectbox("Country", ["France", "Germany", "Spain"], index=1)
            gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
            is_active = st.toggle("Active member", value=False)
            products = st.select_slider("Number of products", [1, 2, 3, 4], value=1)
            balance = st.number_input("Balance (€)", 0, 260_000, 120_000, step=5_000)
            credit = st.slider("Credit score", 350, 850, 650)
            tenure = st.slider("Tenure (years)", 0, 10, 5)
            has_card = st.toggle("Has credit card", value=True)
            salary = st.number_input("Estimated salary (€)", 0, 200_000, 100_000, step=5_000)

    customer = pd.DataFrame([{
        "CreditScore": credit, "Geography": geo, "Gender": gender, "Age": age, "Tenure": tenure,
        "Balance": balance, "NumOfProducts": products, "HasCrCard": int(has_card),
        "IsActiveMember": int(is_active), "EstimatedSalary": salary}])
    p = model.predict_proba(prepare_features(customer, model_columns))[0, 1]

    with b:
        with card():
            color = PINK if p >= 0.7 else (AMBER if p >= 0.4 else TEAL)
            st.markdown('<div class="card-title">Churn probability</div>'
                        f'<div class="card-sub">Bank average: {df["Exited"].mean():.1%}</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(ring_gauge(p, f"{risk_level(p)} risk", color, height=260, dot=11),
                            width="stretch", theme=None, config=NO_BAR)

            # Effect of (re)activation: a practical recommendation for the bank
            alt = customer.assign(IsActiveMember=1 - int(is_active))
            p_alt = model.predict_proba(prepare_features(alt, model_columns))[0, 1]
            if not is_active:
                st.success(f"💡 If this customer becomes **active**, risk drops **{p:.0%} → {p_alt:.0%}**.")
            else:
                st.info(f"If this customer becomes **inactive**, risk changes **{p:.0%} → {p_alt:.0%}**.")

        with card():
            st.markdown('<div class="card-title">Same profile, risk at different ages</div>',
                        unsafe_allow_html=True)
            ages = np.arange(18, 93)
            curve = pd.concat([customer.assign(Age=x) for x in ages], ignore_index=True)
            r = model.predict_proba(prepare_features(curve, model_columns))[:, 1]
            fig = go.Figure(go.Scatter(x=ages, y=r, mode="lines", line=dict(color=PURPLE, width=3, shape="spline"),
                                       fill="tozeroy", fillcolor=hex_to_rgba(PURPLE, 0.08),
                                       hovertemplate="Age %{x}: %{y:.0%}<extra></extra>"))
            fig.add_vline(x=age, line_dash="dot", line_color=MUTED)
            fig.update_layout(template=TEMPLATE, height=260, yaxis_tickformat=".0%", xaxis_title="Age",
                              yaxis_title="Risk", margin=dict(t=10, l=0, r=0, b=0))
            st.plotly_chart(fig, width="stretch", theme=None, config=NO_BAR)

# ================================================================== 5. MODEL
elif page == "🤖 Model":
    header("Model comparison", "Model")
    st.caption("Test set: 2,000 customers (stratified 80/20 split). "
               "Cost assumption: lost customer = 1,000 AZN, retention offer = 100 AZN")

    results = pd.DataFrame({
        "Model": ["Baseline (predict 'stays' for all)", "Logistic Regression", "Logistic Regression (balanced)",
                  "Decision Tree (depth=3, balanced)", "Random Forest (balanced)"],
        "Recall": [0.00, 0.18, 0.70, 0.65, 0.73],
        "Precision": [np.nan, 0.59, 0.37, 0.46, 0.52],
        "Cost (AZN)": [407_000, 344_700, 198_800, 201_000, 166_200],
    })
    best = results.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected model", "Random Forest")
    c2.metric("Recall", f"{best['Recall']:.0%}", help="Share of churning customers the model catches")
    c3.metric("Savings vs. baseline", f"{407_000 - best['Cost (AZN)']:,.0f} AZN")

    a, b = st.columns([1.3, 1], gap="medium")
    with a:
        with card():
            fig = px.bar(results, x="Cost (AZN)", y="Model", orientation="h", template=TEMPLATE,
                         text=results["Cost (AZN)"].map("{:,.0f}".format),
                         title="Total cost to the bank (lower is better)")
            fig.update_traces(marker_color=[(PURPLE_LIGHT if i < 4 else PURPLE) for i in range(5)],
                              marker_cornerradius=6, textposition="outside")
            fig.update_layout(height=340, yaxis_title=None, margin=dict(t=50, r=90), xaxis_range=[0, 470_000])
            st.plotly_chart(fig, width="stretch", theme=None)
    with b:
        with card():
            imp = pd.Series(model.feature_importances_, index=model_columns).sort_values()
            fig = px.bar(x=imp.values, y=imp.index, orientation="h", template=TEMPLATE,
                         title="Feature importance (Random Forest)")
            fig.update_traces(marker_color=PURPLE, marker_cornerradius=4)
            fig.update_layout(height=340, xaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None,
                              margin=dict(t=50))
            st.plotly_chart(fig, width="stretch", theme=None)

    with card():
        shown = results.assign(
            Recall=results["Recall"].map("{:.0%}".format),
            Precision=results["Precision"].map(lambda v: "—" if pd.isna(v) else f"{v:.0%}"),
            **{"Cost (AZN)": results["Cost (AZN)"].map("{:,.0f}".format)})
        st.dataframe(shown, width="stretch", hide_index=True)
        st.markdown('<div class="note">⚠️ Features with many unique values (e.g. EstimatedSalary) '
                    'can look more important than they really are.</div>', unsafe_allow_html=True)
