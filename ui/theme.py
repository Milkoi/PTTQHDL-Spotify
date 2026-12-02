"""Design system cho dashboard: CSS tokens, template Plotly và các thành phần dùng chung.

Xem DESIGN_SYSTEM.md để biết quy tắc. Không dùng emoji làm icon; icon là Material Symbols.
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

COLORS = {
    "primary": "#1E40AF", "secondary": "#3B82F6", "accent": "#D97706",
    "bg": "#F8FAFC", "surface": "#FFFFFF", "border": "#E2E8F0",
    "fg": "#0F172A", "muted": "#475569", "danger": "#DC2626", "success": "#15803D",
}
# Bảng màu định danh an toàn cho mù màu
CATEGORICAL = ["#1E40AF", "#D97706", "#0F766E", "#BE123C",
               "#0891B2", "#65A30D", "#7C3AED", "#64748B"]
FONT_UI = "Fira Sans, Segoe UI, sans-serif"
FONT_MONO = "Fira Code, Consolas, monospace"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600&display=swap');
:root {{
  --primary:{COLORS['primary']}; --secondary:{COLORS['secondary']}; --bg:{COLORS['bg']};
  --surface:{COLORS['surface']}; --border:{COLORS['border']}; --fg:{COLORS['fg']};
  --muted:{COLORS['muted']}; --radius:8px; --shadow:0 1px 2px rgba(15,23,42,.05);
}}
/* Không đặt font cho button/span/label để không phá icon ligature của Material Symbols */
.stApp p, .stApp li, .stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3,
.stApp [data-testid="stMetricLabel"], .stApp [role="tab"] p {{ font-family:{FONT_UI}; }}
.stApp {{ background:var(--bg); color:var(--fg); }}
/* --- layout --- */
.block-container {{ max-width:1440px; padding:24px 32px 64px; }}
header[data-testid="stHeader"] {{ background:transparent; }}
@media (max-width: 1100px) {{
  [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap; row-gap:12px; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ min-width:calc(33% - 16px); }}
}}
@media (max-width: 768px) {{
  .block-container {{ padding:16px 16px 48px; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ min-width:calc(50% - 16px); }}
}}
@media (max-width: 480px) {{
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ min-width:100%; }}
  h1 {{ font-size:24px !important; line-height:30px; }}
}}
/* --- typography --- */
h1 {{ font-size:28px !important; line-height:34px; font-weight:600 !important; letter-spacing:-.01em; margin:0; padding:0 !important; }}
h2, h3 {{ font-weight:600 !important; letter-spacing:-.005em; }}
h2 {{ font-size:20px !important; }}
h3 {{ font-size:16px !important; }}
p, li, label, .stMarkdown {{ font-size:14px; line-height:22px; }}
.stCaption, [data-testid="stCaptionContainer"] {{ color:var(--muted); font-size:12px; }}
/* --- page header --- */
.ph {{ border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:24px; }}
.ph .eyebrow {{ font-size:12px; font-weight:500; color:var(--primary); text-transform:uppercase; letter-spacing:.06em; margin-bottom:4px; }}
.ph .sub {{ color:var(--muted); font-size:14px; margin-top:6px; max-width:75ch; }}
/* --- section --- */
.sec {{ margin:32px 0 12px; }}
.sec .t {{ font-size:16px; font-weight:600; }}
.sec .d {{ color:var(--muted); font-size:13px; margin-top:2px; max-width:75ch; }}
/* --- sidebar --- */
section[data-testid="stSidebar"] {{ background:var(--surface); border-right:1px solid var(--border); min-width:264px; }}
section[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] {{ padding-top:16px; }}
.brand {{ display:flex; align-items:center; gap:10px; font-weight:600; font-size:16px; padding:4px 0 16px; }}
.brand .mark {{ width:28px; height:28px; border-radius:6px; background:var(--primary); color:#fff;
  display:flex; align-items:center; justify-content:center; font-family:{FONT_MONO}; font-size:13px; }}
.nav-label {{ font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin:16px 0 4px; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap:2px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{ padding:8px 10px; border-radius:6px; cursor:pointer;
  transition:background-color .15s ease; width:100%; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:var(--bg); }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background:#EFF6FF; color:var(--primary); font-weight:600; }}
/* --- controls --- */
.stButton > button, .stDownloadButton > button {{ border-radius:6px; font-weight:500; min-height:40px; border:1px solid var(--border);
  transition:background-color .15s ease, border-color .15s ease; box-shadow:var(--shadow); }}
.stButton > button:hover {{ border-color:var(--primary); color:var(--primary); }}
.stButton > button[kind="primary"] {{ background:var(--primary); border-color:var(--primary); color:#fff; }}
.stButton > button[kind="primary"]:hover {{ background:#1E3A8A; color:#fff; }}
:focus-visible {{ outline:2px solid var(--primary) !important; outline-offset:2px; }}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {{ border-radius:6px !important; }}
/* --- tabs --- */
.stTabs [data-baseweb="tab-list"] {{ gap:4px; border-bottom:1px solid var(--border); overflow-x:auto; }}
.stTabs [data-baseweb="tab"] {{ height:40px; padding:0 12px; font-weight:500; color:var(--muted); }}
.stTabs [aria-selected="true"] {{ color:var(--primary); }}
/* --- KPI / metric --- */
[data-testid="stMetric"] {{ background:var(--surface); border:1px solid var(--border); border-radius:var(--radius);
  padding:14px 16px; box-shadow:var(--shadow); }}
[data-testid="stMetricLabel"] p {{ font-size:12px; color:var(--muted); font-weight:500; }}
[data-testid="stMetricValue"] {{ font-family:{FONT_MONO}; font-size:24px; font-weight:500; font-variant-numeric:tabular-nums; }}
/* --- tables, charts, expander, alerts --- */
[data-testid="stDataFrame"] {{ border:1px solid var(--border); border-radius:var(--radius); overflow:hidden; }}
[data-testid="stPlotlyChart"], [data-testid="stImage"] {{ background:var(--surface); border:1px solid var(--border);
  border-radius:var(--radius); padding:8px; }}
[data-testid="stExpander"] {{ border:1px solid var(--border); border-radius:var(--radius); background:var(--surface); }}
[data-testid="stAlert"] {{ border-radius:var(--radius); border:1px solid var(--border); }}
.empty {{ border:1px dashed #CBD5E1; border-radius:var(--radius); background:var(--surface); padding:32px 16px; text-align:center; }}
.empty .t {{ font-weight:600; }}
.empty .d {{ color:var(--muted); font-size:13px; margin-top:4px; }}
.chip {{ display:inline-block; font-size:12px; padding:2px 8px; border:1px solid var(--border); border-radius:999px;
  background:var(--surface); color:var(--muted); margin-right:6px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
</style>
"""


def _register_plotly_template() -> None:
    tpl = go.layout.Template()
    tpl.layout = go.Layout(
        font=dict(family=FONT_UI, size=12, color=COLORS["fg"]),
        title=dict(font=dict(size=14, color=COLORS["fg"]), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=CATEGORICAL,
        colorscale=dict(sequential="Blues", sequentialminus="Blues", diverging="RdBu"),
        xaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"], zerolinecolor=COLORS["border"],
                   ticks="outside", tickcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"], zerolinecolor=COLORS["border"],
                   ticks="outside", tickcolor=COLORS["border"]),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, font=dict(size=11),
                    title=dict(text="")),
        margin=dict(l=48, r=16, t=48, b=48),
        hoverlabel=dict(font_family=FONT_UI, bgcolor="#FFFFFF", bordercolor=COLORS["border"]),
    )
    pio.templates["spotify_ds"] = tpl
    pio.templates.default = "spotify_ds"


def inject_theme() -> None:
    """Gọi một lần ở đầu app."""
    _register_plotly_template()
    st.markdown(_CSS, unsafe_allow_html=True)


# ----------------------------- thành phần dùng chung ----------------------------- #
def sidebar_brand(name: str = "Spotify Analytics", mark: str = "SA") -> None:
    st.sidebar.markdown(f'<div class="brand"><div class="mark" aria-hidden="true">{mark}</div>{name}</div>',
                        unsafe_allow_html=True)


def nav_label(text: str) -> None:
    st.sidebar.markdown(f'<div class="nav-label">{text}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    eb = f'<div class="eyebrow">{eyebrow}</div>' if eyebrow else ""
    sub = f'<div class="sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="ph">{eb}<h1>{title}</h1>{sub}</div>', unsafe_allow_html=True)


def section(title: str, desc: str = "") -> None:
    d = f'<div class="d">{desc}</div>' if desc else ""
    st.markdown(f'<div class="sec"><div class="t">{title}</div>{d}</div>', unsafe_allow_html=True)


def empty_state(title: str, hint: str = "") -> None:
    h = f'<div class="d">{hint}</div>' if hint else ""
    st.markdown(f'<div class="empty"><div class="t">{title}</div>{h}</div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for c, (label, value) in zip(cols, items):
        c.metric(label, value)


def show(fig, **kw) -> None:
    """Hiển thị biểu đồ Plotly với cấu hình thống nhất."""
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False,
                                                   "modeBarButtonsToRemove": ["lasso2d", "select2d"]}, **kw)
