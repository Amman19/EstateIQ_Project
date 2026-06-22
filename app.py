import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from streamlit_lottie import st_lottie

# ── PAGE CONFIGURATION ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="EstateIQ Analytics",
    layout="wide",
    initial_sidebar_state="collapsed",
    page_icon="🏙️"
)

# ── CUSTOM CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ─── ROOT TOKENS ─── */
:root {
    --bg-void:   #02040a;
    --bg-deep:   #070c17;
    --bg-panel:  #0c1220;
    --bg-card:   #111827;
    --bg-lift:   #17202f;

    --cobalt:    #1a6fff;
    --cobalt-dim:#1a4fb5;
    --amber:     #f5a623;
    --amber-pale:#ffd580;
    --jade:      #00c896;
    --jade-dim:  #008f68;
    --crimson:   #ff4d6d;
    --lavender:  #8b8eff;

    --text-bright: #e8edf5;
    --text-body:   #9aa5b8;
    --text-dim:    #4d5a6e;
    --text-hint:   #2e3a4d;

    --line:       rgba(26,111,255,0.12);
    --line-bright: rgba(26,111,255,0.28);
    --line-amber:  rgba(245,166,35,0.2);

    --glow-cobalt: 0 0 30px rgba(26,111,255,0.25), 0 0 60px rgba(26,111,255,0.1);
    --glow-amber:  0 0 30px rgba(245,166,35,0.2), 0 0 60px rgba(245,166,35,0.08);
    --glow-jade:   0 0 30px rgba(0,200,150,0.2);

    --radius-sm: 8px;
    --radius-md: 14px;
    --radius-lg: 20px;
    --radius-xl: 28px;

    --shadow-card: 0 1px 0 rgba(255,255,255,0.03), 0 4px 24px rgba(0,0,0,0.4);
    --shadow-lift: 0 2px 0 rgba(255,255,255,0.04), 0 8px 40px rgba(0,0,0,0.6);
}

/* ─── BASE ─── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg-void) !important;
    color: var(--text-body) !important;
}

.stApp {
    background: var(--bg-void) !important;
    background-image:
        radial-gradient(ellipse 80% 50% at 10% -10%, rgba(26,111,255,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 100%, rgba(245,166,35,0.05) 0%, transparent 50%),
        radial-gradient(ellipse 40% 60% at 50% 50%, rgba(0,200,150,0.03) 0%, transparent 70%) !important;
}

/* Animated background grid */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(26,111,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(26,111,255,0.025) 1px, transparent 1px);
    background-size: 48px 48px;
    pointer-events: none;
    z-index: 0;
    animation: gridPulse 8s ease-in-out infinite alternate;
}
@keyframes gridPulse {
    from { opacity: 0.5; }
    to   { opacity: 1; }
}

/* ─── SCROLLBAR ─── */
::-webkit-scrollbar { width: 3px; height: 3px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--cobalt-dim); border-radius: 3px; }

/* ─── HIDE STREAMLIT CHROME ─── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 0.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 1440px !important;
    position: relative;
    z-index: 1;
}

/* ═══════════════════════════════════════════════════
   LOGIN PAGE
═══════════════════════════════════════════════════ */
.login-scene {
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 40px 20px;
}

.login-card {
    width: 100%;
    max-width: 440px;
    background: linear-gradient(160deg, var(--bg-panel) 0%, var(--bg-deep) 100%);
    border: 1px solid var(--line-bright);
    border-radius: var(--radius-xl);
    padding: 44px 40px 36px;
    box-shadow: var(--shadow-lift), var(--glow-cobalt);
    position: relative;
    overflow: hidden;
    animation: cardReveal 0.7s cubic-bezier(0.16,1,0.3,1) both;
}

@keyframes cardReveal {
    from { opacity: 0; transform: translateY(24px) scale(0.97); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
}

.login-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg,
        transparent 0%,
        rgba(26,111,255,0.6) 30%,
        rgba(245,166,35,0.6) 70%,
        transparent 100%);
    animation: shimmerLine 3s ease-in-out infinite;
}
@keyframes shimmerLine {
    0%,100% { opacity: 0.5; }
    50%      { opacity: 1; }
}

.login-card::after {
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(26,111,255,0.08) 0%, transparent 70%);
    pointer-events: none;
}

.login-wordmark {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -1.5px;
    background: linear-gradient(135deg, #e8edf5 30%, var(--amber-pale) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
    margin-bottom: 4px;
    text-align: center;
}

.login-sub {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    font-weight: 400;
    letter-spacing: 3.5px;
    text-transform: uppercase;
    color: var(--text-dim);
    margin-bottom: 8px;
    text-align: center;
}

.login-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--line-bright), transparent);
    margin: 24px 0;
}

.login-hint {
    text-align: center;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--text-hint);
    letter-spacing: 1px;
    margin-top: 20px;
    padding: 12px;
    background: rgba(255,255,255,0.02);
    border-radius: var(--radius-sm);
    border: 1px solid rgba(255,255,255,0.03);
}

/* floating orbs behind login */
.orb {
    position: fixed;
    border-radius: 50%;
    filter: blur(80px);
    pointer-events: none;
    animation: orbFloat 12s ease-in-out infinite alternate;
}
.orb-1 {
    width: 500px; height: 500px;
    top: -100px; left: -100px;
    background: radial-gradient(circle, rgba(26,111,255,0.12) 0%, transparent 70%);
}
.orb-2 {
    width: 400px; height: 400px;
    bottom: -100px; right: -50px;
    background: radial-gradient(circle, rgba(245,166,35,0.1) 0%, transparent 70%);
    animation-delay: -5s;
}
@keyframes orbFloat {
    from { transform: translate(0,0) scale(1); }
    to   { transform: translate(30px, 20px) scale(1.1); }
}

/* ═══════════════════════════════════════════════════
   TOP NAVIGATION
═══════════════════════════════════════════════════ */
.nav-shell {
    position: relative;
    background: linear-gradient(180deg, var(--bg-panel) 0%, rgba(7,12,23,0.95) 100%);
    border: 1px solid var(--line);
    border-radius: var(--radius-lg);
    padding: 10px 16px;
    margin-bottom: 20px;
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    box-shadow: var(--shadow-card);
}

.nav-shell::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg,
        transparent 0%,
        var(--cobalt) 20%,
        var(--amber) 50%,
        var(--cobalt) 80%,
        transparent 100%);
    opacity: 0.35;
    border-radius: var(--radius-lg) var(--radius-lg) 0 0;
    animation: navSweep 6s linear infinite;
    background-size: 200% 100%;
}
@keyframes navSweep {
    0%   { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

.nav-brand {
    font-family: 'Syne', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(120deg, var(--text-bright), var(--amber-pale));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.badge-premium {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: linear-gradient(135deg, rgba(245,166,35,0.15), rgba(245,166,35,0.05));
    border: 1px solid rgba(245,166,35,0.3);
    color: var(--amber);
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    font-weight: 500;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    margin-left: 10px;
    vertical-align: middle;
}

.badge-standard {
    background: linear-gradient(135deg, rgba(26,111,255,0.12), rgba(26,111,255,0.04));
    border: 1px solid rgba(26,111,255,0.25);
    color: #6fa3ff;
}

/* ═══════════════════════════════════════════════════
   PAGE HEADERS
═══════════════════════════════════════════════════ */
.page-head {
    margin: 4px 0 24px;
    position: relative;
    padding-left: 20px;
}
.page-head::before {
    content: '';
    position: absolute;
    left: 0; top: 4px; bottom: 4px;
    width: 3px;
    background: linear-gradient(180deg, var(--cobalt), var(--amber));
    border-radius: 3px;
    box-shadow: 0 0 12px var(--cobalt);
}
.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.8px;
    color: var(--text-bright);
    line-height: 1.1;
    margin: 0 0 4px;
}
.page-subtitle {
    font-size: 13px;
    color: var(--text-dim);
    font-weight: 400;
    letter-spacing: 0.2px;
}

/* ═══════════════════════════════════════════════════
   METRIC CARDS
═══════════════════════════════════════════════════ */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 24px;
}

.kpi-card {
    background: linear-gradient(145deg, var(--bg-card) 0%, var(--bg-panel) 100%);
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    cursor: default;
    transition: transform 0.3s cubic-bezier(0.34,1.56,0.64,1),
                box-shadow 0.3s ease,
                border-color 0.3s ease;
    box-shadow: var(--shadow-card);
    animation: cardFadeIn 0.5s ease both;
}
.kpi-card:nth-child(1) { animation-delay: 0.05s; }
.kpi-card:nth-child(2) { animation-delay: 0.1s; }
.kpi-card:nth-child(3) { animation-delay: 0.15s; }
.kpi-card:nth-child(4) { animation-delay: 0.2s; }

@keyframes cardFadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

.kpi-card:hover {
    transform: translateY(-4px);
    border-color: var(--line-bright);
    box-shadow: var(--shadow-lift), var(--glow-cobalt);
}

.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--cobalt), transparent);
    opacity: 0;
    transition: opacity 0.3s ease;
}
.kpi-card:hover::before { opacity: 1; }

.kpi-card::after {
    content: '';
    position: absolute;
    bottom: -30px; right: -30px;
    width: 100px; height: 100px;
    background: radial-gradient(circle, rgba(26,111,255,0.06) 0%, transparent 70%);
    border-radius: 50%;
    transition: transform 0.3s ease;
}
.kpi-card:hover::after { transform: scale(1.5); }

.kpi-icon {
    width: 32px; height: 32px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px;
    margin-bottom: 14px;
    background: rgba(26,111,255,0.12);
    border: 1px solid rgba(26,111,255,0.2);
}

.kpi-label {
    font-family: 'DM Mono', monospace;
    font-size: 9.5px;
    text-transform: uppercase;
    letter-spacing: 2.5px;
    color: var(--text-dim);
    margin-bottom: 6px;
}

.kpi-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text-bright);
    letter-spacing: -0.8px;
    line-height: 1;
    margin-bottom: 6px;
}

.kpi-sub {
    font-size: 11px;
    color: var(--text-dim);
    display: flex; align-items: center; gap: 4px;
}

.kpi-trend-up   { color: var(--jade); }
.kpi-trend-down { color: var(--crimson); }

/* ═══════════════════════════════════════════════════
   SECTION HEADERS
═══════════════════════════════════════════════════ */
.sec-head {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 24px 0 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--line);
}
.sec-dot {
    width: 6px; height: 6px;
    background: var(--cobalt);
    border-radius: 50%;
    box-shadow: 0 0 8px var(--cobalt);
    flex-shrink: 0;
    animation: dotPulse 2s ease-in-out infinite;
}
@keyframes dotPulse {
    0%,100% { box-shadow: 0 0 6px var(--cobalt); transform: scale(1); }
    50%      { box-shadow: 0 0 14px var(--cobalt); transform: scale(1.3); }
}
.sec-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--text-bright);
}
.sec-line {
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--line), transparent);
}

/* ═══════════════════════════════════════════════════
   STAT PILLS
═══════════════════════════════════════════════════ */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
    gap: 10px;
    margin: 14px 0;
}

.stat-pill {
    background: var(--bg-panel);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: 14px 16px;
    cursor: default;
    transition: all 0.25s cubic-bezier(0.34,1.56,0.64,1);
    position: relative;
    overflow: hidden;
}
.stat-pill::before {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(135deg, rgba(26,111,255,0.05), transparent);
    opacity: 0;
    transition: opacity 0.25s;
}
.stat-pill:hover {
    transform: scale(1.04) translateY(-2px);
    border-color: var(--line-bright);
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.stat-pill:hover::before { opacity: 1; }

.pill-label {
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--text-dim);
    margin-bottom: 5px;
}
.pill-val {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--amber);
    letter-spacing: -0.3px;
}

/* ═══════════════════════════════════════════════════
   TABS
═══════════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-panel) !important;
    border-radius: var(--radius-md) !important;
    padding: 5px !important;
    gap: 3px !important;
    border: 1px solid var(--line) !important;
    margin-bottom: 20px !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: var(--radius-sm) !important;
    color: var(--text-dim) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    padding: 8px 20px !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.2px !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-body) !important;
    background: rgba(255,255,255,0.04) !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(26,111,255,0.18), rgba(26,111,255,0.06)) !important;
    color: #6fa3ff !important;
    border: 1px solid rgba(26,111,255,0.3) !important;
    box-shadow: 0 0 16px rgba(26,111,255,0.1) !important;
}

/* ─── TAB PANEL ─── */
.stTabs [data-baseweb="tab-panel"] { animation: tabSlide 0.3s ease both; }
@keyframes tabSlide {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ═══════════════════════════════════════════════════
   FORM CONTROLS
═══════════════════════════════════════════════════ */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background: var(--bg-panel) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-bright) !important;
    font-family: 'DM Sans', sans-serif !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stSelectbox > div > div:focus-within,
.stNumberInput > div > div:focus-within,
.stTextInput > div > div:focus-within {
    border-color: rgba(26,111,255,0.5) !important;
    box-shadow: 0 0 0 3px rgba(26,111,255,0.1) !important;
}
.stSelectbox > div > div:hover,
.stNumberInput > div > div:hover {
    border-color: var(--line-bright) !important;
}
.stSelectbox label, .stNumberInput label, .stTextInput label, .stSlider label {
    font-family: 'DM Mono', monospace !important;
    font-size: 10px !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    color: var(--text-dim) !important;
}

/* ═══════════════════════════════════════════════════
   BUTTONS
═══════════════════════════════════════════════════ */
.stButton > button {
    background: var(--bg-panel) !important;
    border: 1px solid var(--line) !important;
    color: var(--text-body) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    letter-spacing: 0.3px !important;
    padding: 8px 16px !important;
    transition: all 0.2s cubic-bezier(0.34,1.56,0.64,1) !important;
    position: relative !important;
    overflow: hidden !important;
}
.stButton > button::before {
    content: '' !important;
    position: absolute !important;
    inset: 0 !important;
    background: linear-gradient(135deg, rgba(26,111,255,0.08), transparent) !important;
    opacity: 0 !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    border-color: var(--line-bright) !important;
    color: #6fa3ff !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.3) !important;
}
.stButton > button:hover::before { opacity: 1 !important; }

.stButton > button:active { transform: translateY(0) !important; }

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--cobalt), var(--cobalt-dim)) !important;
    border-color: transparent !important;
    color: #fff !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 20px rgba(26,111,255,0.3) !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #2a7fff, var(--cobalt)) !important;
    color: #fff !important;
    box-shadow: 0 6px 28px rgba(26,111,255,0.5) !important;
    transform: translateY(-2px) !important;
}

/* ═══════════════════════════════════════════════════
   CHART WRAPPER — separated with margin so charts never touch
═══════════════════════════════════════════════════ */
.chart-shell {
    background: var(--bg-panel);
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    padding: 2px;
    margin-bottom: 18px;
    transition: box-shadow 0.3s ease, border-color 0.3s ease;
    overflow: hidden;
}
.chart-shell:hover {
    border-color: var(--line-bright);
    box-shadow: var(--glow-cobalt);
}

/* ═══════════════════════════════════════════════════
   HYPOTHESIS BOX
═══════════════════════════════════════════════════ */
.hyp-box {
    background: linear-gradient(135deg, rgba(26,111,255,0.06), rgba(245,166,35,0.03));
    border: 1px solid var(--line);
    border-left: 2px solid var(--cobalt);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    padding: 16px 20px;
    margin: 10px 0;
    font-size: 13.5px;
    line-height: 1.75;
    color: var(--text-body);
    transition: border-color 0.25s, box-shadow 0.25s;
}
.hyp-box:hover {
    border-left-color: var(--amber);
    box-shadow: -4px 0 20px rgba(245,166,35,0.1);
}
.hyp-title {
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 2.5px;
    color: var(--cobalt);
    margin-bottom: 8px;
    opacity: 0.9;
}

/* ═══════════════════════════════════════════════════
   RESULT CARDS (hypothesis / stats results)
═══════════════════════════════════════════════════ */
.result-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
}
.result-item {}
.result-item .r-label {
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--text-dim);
    margin-bottom: 4px;
}
.result-item .r-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
}

/* ═══════════════════════════════════════════════════
   PREDICTION CARD
═══════════════════════════════════════════════════ */
.pred-reveal {
    background: linear-gradient(145deg, rgba(0,200,150,0.1), rgba(0,200,150,0.03));
    border: 1px solid rgba(0,200,150,0.3);
    border-radius: var(--radius-lg);
    padding: 36px 28px;
    text-align: center;
    margin-top: 16px;
    position: relative;
    overflow: hidden;
    animation: predReveal 0.6s cubic-bezier(0.16,1,0.3,1) both;
}
@keyframes predReveal {
    from { opacity: 0; transform: scale(0.94) translateY(16px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
}
.pred-reveal::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--jade), transparent);
    animation: shimmerLine 2s ease-in-out infinite;
}
.pred-reveal::after {
    content: '';
    position: absolute;
    top: 50%; left: 50%;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(0,200,150,0.06) 0%, transparent 70%);
    transform: translate(-50%,-50%);
    pointer-events: none;
    animation: orbFloat 4s ease-in-out infinite alternate;
}
.pred-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 3px;
    color: var(--jade-dim);
    margin-bottom: 10px;
}
.pred-amount {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    color: var(--jade);
    letter-spacing: -2px;
    line-height: 1;
    margin-bottom: 10px;
    text-shadow: 0 0 40px rgba(0,200,150,0.3);
}
.pred-range {
    font-size: 12px;
    color: var(--text-dim);
    font-family: 'DM Mono', monospace;
}

/* ═══════════════════════════════════════════════════
   DATAFRAME
═══════════════════════════════════════════════════ */
.stDataFrame {
    border-radius: var(--radius-md) !important;
    overflow: hidden !important;
    border: 1px solid var(--line) !important;
}
.stDataFrame [data-testid="stDataFrameResizable"] {
    background: var(--bg-panel) !important;
}

/* ═══════════════════════════════════════════════════
   ALERTS
═══════════════════════════════════════════════════ */
.stSuccess {
    background: rgba(0,200,150,0.07) !important;
    border: 1px solid rgba(0,200,150,0.25) !important;
    border-radius: var(--radius-sm) !important;
}
.stInfo {
    background: rgba(26,111,255,0.07) !important;
    border: 1px solid rgba(26,111,255,0.25) !important;
    border-radius: var(--radius-sm) !important;
}
.stWarning {
    background: rgba(245,166,35,0.07) !important;
    border: 1px solid rgba(245,166,35,0.25) !important;
    border-radius: var(--radius-sm) !important;
}
.stError {
    background: rgba(255,77,109,0.07) !important;
    border: 1px solid rgba(255,77,109,0.25) !important;
    border-radius: var(--radius-sm) !important;
}

/* ═══════════════════════════════════════════════════
   SLIDER
═══════════════════════════════════════════════════ */
.stSlider [data-baseweb="slider"] [role="slider"] {
    background: var(--cobalt) !important;
    border-color: var(--cobalt) !important;
    box-shadow: 0 0 12px rgba(26,111,255,0.4) !important;
    transition: transform 0.2s !important;
}
.stSlider [data-baseweb="slider"] [role="slider"]:hover {
    transform: scale(1.3) !important;
}
.stSlider [data-testid="stTickBar"] {
    color: var(--text-dim) !important;
}

/* ═══════════════════════════════════════════════════
   FILTER CONTAINER
═══════════════════════════════════════════════════ */
.filter-bar {
    background: var(--bg-panel);
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    padding: 16px 20px;
    margin-bottom: 18px;
    display: flex;
    gap: 16px;
    align-items: flex-end;
    flex-wrap: wrap;
}

/* ═══════════════════════════════════════════════════
   DIVIDER
═══════════════════════════════════════════════════ */
hr { border-color: var(--line) !important; }

/* ═══════════════════════════════════════════════════
   CONFIDENCE INTERVAL BOX
═══════════════════════════════════════════════════ */
.ci-box {
    background: linear-gradient(135deg, rgba(26,111,255,0.07), rgba(245,166,35,0.04));
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    padding: 18px 22px;
    margin-top: 16px;
    font-size: 14px;
    line-height: 1.7;
    transition: transform 0.25s, box-shadow 0.25s;
}
.ci-box:hover {
    transform: translateY(-2px);
    box-shadow: var(--glow-cobalt);
}
.ci-title {
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 2.5px;
    color: var(--cobalt);
    margin-bottom: 8px;
}

/* ═══════════════════════════════════════════════════
   DOWNLOAD BUTTON
═══════════════════════════════════════════════════ */
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(245,166,35,0.15), rgba(245,166,35,0.05)) !important;
    border: 1px solid rgba(245,166,35,0.35) !important;
    color: var(--amber) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(245,166,35,0.25), rgba(245,166,35,0.1)) !important;
    box-shadow: var(--glow-amber) !important;
    transform: translateY(-1px) !important;
}

/* ═══════════════════════════════════════════════════
   RECORD COUNT BADGE
═══════════════════════════════════════════════════ */
.record-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(26,111,255,0.08);
    border: 1px solid rgba(26,111,255,0.2);
    border-radius: 20px;
    padding: 4px 14px;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    color: #6fa3ff;
    margin: 8px 0 14px;
}
.record-badge::before {
    content: '';
    width: 6px; height: 6px;
    background: var(--cobalt);
    border-radius: 50%;
    box-shadow: 0 0 6px var(--cobalt);
    animation: dotPulse 2s ease-in-out infinite;
}
</style>
""", unsafe_allow_html=True)

# ── PLOTLY DARK THEME ────────────────────────────────────────────────────────
CHART_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(7,12,23,0.6)",
    font=dict(family="DM Sans, sans-serif", color="#9aa5b8"),
    margin=dict(l=40, r=20, t=50, b=40),
)

COLORS = [
    "#1a6fff", "#f5a623", "#00c896", "#ff4d6d",
    "#8b8eff", "#34d399", "#fb923c", "#f472b6"
]

def apply_theme(fig, title=""):
    fig.update_layout(
        **CHART_THEME,
        title=dict(
            text=title,
            font=dict(family="Syne, sans-serif", color="#e8edf5", size=14)
        ),
        hoverlabel=dict(
            bgcolor="#0c1220",
            font_size=12,
            font_family="DM Sans",
            bordercolor="rgba(26,111,255,0.3)"
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(26,111,255,0.15)",
            borderwidth=1,
            font=dict(size=11, family="DM Sans")
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.03)",
        zerolinecolor="rgba(255,255,255,0.06)",
        tickfont=dict(family="DM Mono", size=10, color="#4d5a6e")
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.03)",
        zerolinecolor="rgba(255,255,255,0.06)",
        tickfont=dict(family="DM Mono", size=10, color="#4d5a6e")
    )
    return fig

# ── DATA ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("house_info.csv")
    df = df.dropna(subset=['price', 'bed', 'bath', 'acre_lot', 'house_size'])
    df['price_bin'] = pd.cut(df['price'],
        bins=[0,100000,250000,500000,750000,1000000,float('inf')],
        labels=['<100K','100-250K','250-500K','500-750K','750K-1M','>1M'])
    return df

def load_lottie(url):
    try:
        r = requests.get(url, timeout=5)
        return r.json() if r.status_code == 200 else None
    except:
        return None

# ── SESSION STATE ─────────────────────────────────────────────────────────────
for k, v in [('logged_in', False), ('role', None), ('page', 'Data Overview')]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── LOGIN ─────────────────────────────────────────────────────────────────────
def login_page():
    st.markdown("""
    <div class="orb orb-1"></div>
    <div class="orb orb-2"></div>
    """, unsafe_allow_html=True)

    lottie = load_lottie("https://assets5.lottiefiles.com/packages/lf20_1cazwtnc.json")

    col1, col2, col3 = st.columns([1, 1.1, 1])
    with col2:
        st.markdown('<div style="padding-top:60px;">', unsafe_allow_html=True)
        st.markdown('<div class="login-card">', unsafe_allow_html=True)

        # ── Project name goes FIRST — inside the card, above the animation ──
        st.markdown("""
            <div class="login-wordmark">EstateIQ</div>
            <div class="login-sub">Analytics Engine &nbsp;&middot;&nbsp; v2.0</div>
        """, unsafe_allow_html=True)

        # ── Lottie animation rendered BELOW the wordmark ──
        if lottie:
            st_lottie(lottie, height=110, key="login_anim")
        else:
            st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter username")
            password = st.text_input("Password", type="password", placeholder="Enter password")

            st.markdown('<div style="height:4px;"></div>', unsafe_allow_html=True)

            if st.form_submit_button("Authenticate", use_container_width=True, type="primary"):
                if username == "admin" and password == "1234":
                    st.session_state.update(logged_in=True, role="Premium")
                    st.rerun()
                elif username == "user" and password == "0000":
                    st.session_state.update(logged_in=True, role="Standard")
                    st.rerun()
                else:
                    st.error("Invalid credentials. Use admin/1234 or user/0000")

        st.markdown('<div class="login-divider"></div>', unsafe_allow_html=True)
        st.markdown("""
            <div class="login-hint">
                admin&nbsp;/&nbsp;1234 &nbsp;&nbsp;&middot;&nbsp;&nbsp; user&nbsp;/&nbsp;0000
            </div>
        """, unsafe_allow_html=True)
        st.markdown('</div></div>', unsafe_allow_html=True)

# ── NAV BANNER ───────────────────────────────────────────────────────────────
def nav_banner():
    badge_cls = "badge-premium" if st.session_state['role'] == "Premium" else "badge-premium badge-standard"
    st.markdown(f"""
        <div class="nav-shell">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
                <div style="display:flex;align-items:center;">
                    <span class="nav-brand">EstateIQ</span>
                    <span class="{badge_cls}">{st.session_state['role']}</span>
                </div>
                <div style="font-family:'DM Mono',monospace;font-size:9px;color:#2e3a4d;letter-spacing:1.5px;">
                    REAL ESTATE ANALYTICS
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    pages = ["Data Overview", "Charts & Graphs", "Statistics Lab", "Regression & Prediction"]
    if st.session_state['role'] == "Premium":
        pages.append("Premium Analytics")

    cols = st.columns([2.5] + [1]*len(pages) + [0.8])

    with cols[0]:
        st.markdown("<div style='padding-top:10px;font-family:DM Mono,monospace;font-size:9px;color:#2e3a4d;letter-spacing:2px;'>NAVIGATION</div>", unsafe_allow_html=True)

    for i, p in enumerate(pages):
        with cols[i+1]:
            if st.button(p, use_container_width=True, key=f"nav_{i}"):
                st.session_state['page'] = p
                st.rerun()

    with cols[-1]:
        if st.button("Logout", use_container_width=True):
            st.session_state.update(logged_in=False, role=None, page='Data Overview')
            st.rerun()

    return st.session_state['page']

# ── PAGE 1: DATA OVERVIEW ────────────────────────────────────────────────────
def page_data_overview(df):
    st.markdown("""
        <div class="page-head">
            <div class="page-title">Data Overview</div>
            <div class="page-subtitle">Explore the raw dataset, apply filters, and view summary statistics</div>
        </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Total Records",   f"{len(df):,}",                   "properties indexed",   "↑"),
        ("Average Price",   f"${df['price'].mean():,.0f}",     "across all listings",  "↗"),
        ("Median Price",    f"${df['price'].median():,.0f}",   "50th percentile",      "→"),
        ("Average Size",    f"{df['house_size'].mean():,.0f}", "sq ft mean",           "↑"),
    ]
    icons = ["#", "$", "~", "[]"]
    for col, (label, val, sub, trend), icon in zip([c1,c2,c3,c4], metrics, icons):
        with col:
            st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-icon">{icon}</div>
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">
                        <span class="kpi-trend-up">{trend}</span>&nbsp;{sub}
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    st.markdown("""
        <div class="sec-head">
            <div class="sec-dot"></div>
            <div class="sec-title">Filters</div>
            <div class="sec-line"></div>
        </div>
    """, unsafe_allow_html=True)

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        cities = ["All Cities"] + sorted(df['city'].dropna().unique().tolist())[:100]
        city = st.selectbox("City", cities)
    with fc2:
        statuses = ["All Statuses"] + sorted(df['status'].dropna().unique().tolist())
        status = st.selectbox("Listing Status", statuses)
    with fc3:
        price_range = st.select_slider("Price Range",
            options=["All", "<100K", "100-250K", "250-500K", "500-750K", "750K-1M", ">1M"],
            value="All")

    fdf = df.copy()
    if city != "All Cities":     fdf = fdf[fdf['city'] == city]
    if status != "All Statuses": fdf = fdf[fdf['status'] == status]
    if price_range != "All":     fdf = fdf[fdf['price_bin'] == price_range]

    st.markdown(f"""
        <div class="record-badge">{len(fdf):,} records match current filters</div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["  Raw Data  ", "  Summary Statistics  "])

    with tab1:
        disp = fdf.copy()
        disp.index = np.arange(1, len(disp)+1)
        st.dataframe(disp, use_container_width=True, height=420)

    with tab2:
        num_cols = ['price','bed','bath','acre_lot','house_size']
        desc = fdf[num_cols].describe().round(2)
        st.dataframe(desc, use_container_width=True)

        prices = fdf['price'].dropna()
        if len(prices) > 1:
            ci = stats.t.interval(0.95, len(prices)-1, loc=np.mean(prices), scale=stats.sem(prices))
            st.markdown(f"""
                <div class="ci-box">
                    <div class="ci-title">95% Confidence Interval — Mean Price</div>
                    We are 95% confident the true population mean price lies between
                    <strong style="color:#6fa3ff;">${ci[0]:,.2f}</strong> and
                    <strong style="color:#f5a623;">${ci[1]:,.2f}</strong>
                    &nbsp;&mdash;&nbsp; based on <strong style="color:#e8edf5;">{len(prices):,}</strong> observations (t-distribution).
                </div>
            """, unsafe_allow_html=True)

# ── PAGE 2: CHARTS & GRAPHS ──────────────────────────────────────────────────
def page_charts(df):
    st.markdown("""
        <div class="page-head">
            <div class="page-title">Charts & Graphs</div>
            <div class="page-subtitle">Comprehensive visual analysis — distribution, composition, and comparison</div>
        </div>
    """, unsafe_allow_html=True)

    sample = df.sample(min(3000, len(df)), random_state=42)

    tab1, tab2, tab3 = st.tabs(["  Distribution  ", "  Comparison  ", "  Box & Whisker  "])

    # ── TAB 1: Distribution ──
    with tab1:
        c1, c2 = st.columns(2)

        with c1:
            fig = px.histogram(sample, x="price", nbins=50, marginal="violin",
                               color_discrete_sequence=[COLORS[0]], title="Price Distribution")
            apply_theme(fig)
            fig.update_traces(opacity=0.75, marker_line_width=0)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            pie_data = df['price_bin'].value_counts().reset_index()
            pie_data.columns = ['Range','Count']
            fig = px.pie(pie_data, values='Count', names='Range',
                         title="Market Share by Price Range",
                         color_discrete_sequence=COLORS,
                         hole=0.5)
            apply_theme(fig)
            fig.update_traces(
                textposition='outside',
                textinfo='percent+label',
                hovertemplate='<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}',
                pull=[0.025]*len(pie_data),
                marker=dict(line=dict(color='rgba(0,0,0,0)', width=0))
            )
            fig.update_layout(showlegend=False)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        c3, c4 = st.columns(2)

        with c3:
            fig = px.histogram(sample, x="house_size", nbins=40, marginal="box",
                               color_discrete_sequence=[COLORS[2]], title="House Size Distribution")
            apply_theme(fig)
            fig.update_traces(opacity=0.75, marker_line_width=0)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c4:
            bed_data = df['bed'].value_counts().nlargest(8).reset_index()
            bed_data.columns = ['Bedrooms','Count']
            bed_data['Bedrooms'] = bed_data['Bedrooms'].astype(str) + ' bed'
            fig = px.pie(bed_data, values='Count', names='Bedrooms',
                         title="Bedroom Distribution",
                         color_discrete_sequence=COLORS, hole=0.45)
            apply_theme(fig)
            fig.update_traces(
                textposition='inside',
                textinfo='percent+label',
                marker=dict(line=dict(color='rgba(0,0,0,0)', width=0))
            )
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ── TAB 2: Comparison ──
    with tab2:
        c1, c2 = st.columns(2)

        with c1:
            bar_data = df.groupby('bed')['price'].mean().reset_index().query("bed <= 8")
            bar_data.columns = ['Bedrooms','Avg Price']
            fig = px.bar(bar_data, x='Bedrooms', y='Avg Price',
                         title="Average Price by Bedroom Count",
                         color='Avg Price',
                         color_continuous_scale=[[0,'#070c17'],[0.5,'#1a6fff'],[1,'#f5a623']],
                         text='Avg Price')
            fig.update_traces(
                texttemplate='$%{text:,.0f}',
                textposition='outside',
                marker_line_width=0
            )
            apply_theme(fig)
            fig.update_layout(coloraxis_showscale=False)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            mb = df.groupby('price_bin').agg(avg_bed=('bed','mean'), avg_bath=('bath','mean')).reset_index()
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Avg Bedrooms', x=mb['price_bin'].astype(str), y=mb['avg_bed'],
                                  marker_color=COLORS[0], marker_line_width=0))
            fig.add_trace(go.Bar(name='Avg Bathrooms', x=mb['price_bin'].astype(str), y=mb['avg_bath'],
                                  marker_color=COLORS[1], marker_line_width=0))
            fig.update_layout(barmode='group', title='Avg Beds & Baths by Price Range')
            apply_theme(fig)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        c3, c4 = st.columns(2)

        with c3:
            comp = df[df['bed'].between(1,5)].groupby(['price_bin','bed']).size().reset_index(name='count')
            comp['bed'] = comp['bed'].astype(str) + ' bed'
            fig = px.bar(comp, x='price_bin', y='count', color='bed',
                         title="Listings by Price Range & Bedrooms",
                         color_discrete_sequence=COLORS,
                         barmode='stack')
            apply_theme(fig)
            fig.update_traces(marker_line_width=0)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ── TAB 3: Box & Whisker ──
    with tab3:
        c1, c2 = st.columns(2)

        with c1:
            box_df = df[df['bed'].between(1,6)].copy()
            box_df['bed'] = box_df['bed'].astype(str) + ' bed'
            fig = px.box(box_df, x='bed', y='price',
                         title="Price Distribution by Bedroom Count",
                         color='bed', color_discrete_sequence=COLORS,
                         notched=True, points="outliers")
            apply_theme(fig)
            fig.update_layout(showlegend=False)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            fig = px.box(df, x='price_bin', y='house_size',
                         title="House Size Distribution by Price Range",
                         color='price_bin', color_discrete_sequence=COLORS,
                         notched=True, points=False)
            apply_theme(fig)
            fig.update_layout(showlegend=False)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        c3, c4 = st.columns(2)

        with c3:
            viol_df = df[df['bath'].between(1,5)].copy()
            viol_df['bath'] = viol_df['bath'].astype(str) + ' bath'
            fig = px.violin(viol_df, y='price', x='bath', box=True,
                            title="Price Violin by Bathroom Count",
                            color='bath', color_discrete_sequence=COLORS)
            apply_theme(fig)
            fig.update_layout(showlegend=False)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c4:
            fig = px.box(df[df['acre_lot'] < 5], x='price_bin', y='acre_lot',
                         title="Lot Size Distribution by Price Range",
                         color='price_bin', color_discrete_sequence=COLORS,
                         points="suspectedoutliers")
            apply_theme(fig)
            fig.update_layout(showlegend=False)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# ── PAGE 3: STATISTICS LAB ────────────────────────────────────────────────────
def page_statistics(df):
    st.markdown("""
        <div class="page-head">
            <div class="page-title">Statistics Lab</div>
            <div class="page-subtitle">Descriptive analytics, frequency distributions, and hypothesis testing</div>
        </div>
    """, unsafe_allow_html=True)

    col_choice = st.selectbox("Variable for Analysis", ['price','house_size','bed','bath','acre_lot'])
    data = df[col_choice].dropna()

    st.markdown("""
        <div class="sec-head">
            <div class="sec-dot"></div>
            <div class="sec-title">Descriptive Statistics</div>
            <div class="sec-line"></div>
        </div>
    """, unsafe_allow_html=True)

    mean_v   = data.mean()
    median_v = data.median()
    mode_v   = data.mode().iloc[0]
    std_v    = data.std()
    var_v    = data.var()
    q1,q2,q3 = data.quantile([0.25,0.50,0.75]).values
    iqr_v    = q3 - q1
    skew_v   = data.skew()
    kurt_v   = data.kurtosis()

    deciles    = {f"D{i}": data.quantile(i/10) for i in range(1,10)}
    percentiles = {f"P{p}": data.quantile(p/100) for p in [5,10,25,50,75,90,95,99]}

    stats_items = [
        ("Mean",      f"{mean_v:,.2f}"),
        ("Median",    f"{median_v:,.2f}"),
        ("Mode",      f"{mode_v:,.2f}"),
        ("Std Dev",   f"{std_v:,.2f}"),
        ("Variance",  f"{var_v:,.2f}"),
        ("Q1",        f"{q1:,.2f}"),
        ("Q2 (Med)",  f"{q2:,.2f}"),
        ("Q3",        f"{q3:,.2f}"),
        ("IQR",       f"{iqr_v:,.2f}"),
        ("Skewness",  f"{skew_v:.4f}"),
        ("Kurtosis",  f"{kurt_v:.4f}"),
        ("Count",     f"{len(data):,}"),
    ]

    st.markdown('<div class="stat-grid">', unsafe_allow_html=True)
    for label, val in stats_items:
        st.markdown(f"""
            <div class="stat-pill">
                <div class="pill-label">{label}</div>
                <div class="pill-val">{val}</div>
            </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    pc1, pc2 = st.columns(2)

    with pc1:
        st.markdown("""
            <div class="sec-head">
                <div class="sec-dot"></div>
                <div class="sec-title">Percentiles</div>
                <div class="sec-line"></div>
            </div>
        """, unsafe_allow_html=True)
        pct_df = pd.DataFrame(list(percentiles.items()), columns=["Percentile","Value"])
        pct_df["Value"] = pct_df["Value"].apply(lambda x: f"{x:,.2f}")
        st.dataframe(pct_df, use_container_width=True, hide_index=True)

    with pc2:
        st.markdown("""
            <div class="sec-head">
                <div class="sec-dot"></div>
                <div class="sec-title">Deciles</div>
                <div class="sec-line"></div>
            </div>
        """, unsafe_allow_html=True)
        dec_df = pd.DataFrame(list(deciles.items()), columns=["Decile","Value"])
        dec_df["Value"] = dec_df["Value"].apply(lambda x: f"{x:,.2f}")
        st.dataframe(dec_df, use_container_width=True, hide_index=True)

    st.markdown("""
        <div class="sec-head" style="margin-top:24px;">
            <div class="sec-dot"></div>
            <div class="sec-title">Frequency Distribution</div>
            <div class="sec-line"></div>
        </div>
    """, unsafe_allow_html=True)

    fd1, fd2 = st.columns(2)

    with fd1:
        n_bins = st.slider("Number of bins", 5, 20, 10, key="fd_bins")
        freq_data, bin_edges = np.histogram(data, bins=n_bins)
        freq_df = pd.DataFrame({
            "Bin": [f"{bin_edges[i]:,.0f} – {bin_edges[i+1]:,.0f}" for i in range(len(freq_data))],
            "Frequency": freq_data,
            "Rel. Freq %": (freq_data / len(data) * 100).round(2),
            "Cum. Freq": np.cumsum(freq_data),
            "Cum. %": (np.cumsum(freq_data) / len(data) * 100).round(2),
        })
        st.dataframe(freq_df, use_container_width=True, hide_index=True)

    with fd2:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Frequency", "Cumulative %"),
                            row_heights=[0.6,0.4], vertical_spacing=0.12)
        fig.add_trace(go.Bar(x=freq_df["Bin"], y=freq_df["Frequency"],
                             marker_color=COLORS[0], marker_line_width=0,
                             name="Frequency", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=freq_df["Bin"], y=freq_df["Cum. %"],
                                  mode='lines+markers',
                                  line=dict(color=COLORS[1], width=2),
                                  marker=dict(size=5),
                                  name="Cumulative %", showlegend=False), row=2, col=1)
        fig.update_layout(**CHART_THEME, height=400,
                          title=dict(text=f"Distribution — {col_choice}",
                                     font=dict(family="Syne",color="#e8edf5",size=13)))
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.03)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.03)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
        <div class="sec-head" style="margin-top:24px;">
            <div class="sec-dot"></div>
            <div class="sec-title">Hypothesis Testing</div>
            <div class="sec-line"></div>
        </div>
    """, unsafe_allow_html=True)

    h1, h2 = st.columns(2)

    with h1:
        st.markdown("""
            <div class="hyp-box">
                <div class="hyp-title">One-Sample T-Test</div>
                <strong style="color:#e8edf5;">H&#8320;:</strong> The population mean equals the hypothesized value.<br>
                <strong style="color:#e8edf5;">H&#8321;:</strong> The population mean differs from the hypothesized value.<br>
                Significance level &alpha; = 0.05
            </div>
        """, unsafe_allow_html=True)

        hyp_val = st.number_input(f"Hypothesized mean for {col_choice}", value=float(round(mean_v)))
        t_stat, p_val = stats.ttest_1samp(data, hyp_val)
        ci = stats.t.interval(0.95, len(data)-1, loc=mean_v, scale=stats.sem(data))
        result_color = "#00c896" if p_val > 0.05 else "#ff4d6d"
        decision = "Fail to Reject H\u2080" if p_val > 0.05 else "Reject H\u2080"

        st.markdown(f"""
            <div style="background:var(--bg-panel);border:1px solid {result_color}30;border-radius:var(--radius-md);padding:18px;margin-top:10px;">
                <div class="result-grid">
                    <div class="result-item">
                        <div class="r-label">T-Statistic</div>
                        <div class="r-val" style="color:#6fa3ff;">{t_stat:.4f}</div>
                    </div>
                    <div class="result-item">
                        <div class="r-label">P-Value</div>
                        <div class="r-val" style="color:#f5a623;">{p_val:.4f}</div>
                    </div>
                    <div class="result-item">
                        <div class="r-label">95% CI</div>
                        <div class="r-val" style="color:#8b8eff;font-size:0.85rem;">[{ci[0]:,.0f}, {ci[1]:,.0f}]</div>
                    </div>
                    <div class="result-item">
                        <div class="r-label">Decision</div>
                        <div class="r-val" style="color:{result_color};font-size:0.88rem;">{decision}</div>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with h2:
        st.markdown("""
            <div class="hyp-box">
                <div class="hyp-title">Shapiro-Wilk Normality Test</div>
                <strong style="color:#e8edf5;">H&#8320;:</strong> The data is normally distributed.<br>
                <strong style="color:#e8edf5;">H&#8321;:</strong> The data is NOT normally distributed.<br>
                Uses a random sample of up to 5,000 observations.
            </div>
        """, unsafe_allow_html=True)

        sample_for_sw = data.sample(min(5000, len(data)), random_state=42)
        sw_stat, sw_p = stats.shapiro(sample_for_sw)
        sw_color = "#00c896" if sw_p > 0.05 else "#ff4d6d"
        sw_decision = "Fail to Reject H\u2080 — normal" if sw_p > 0.05 else "Reject H\u2080 — not normal"

        st.markdown(f"""
            <div style="background:var(--bg-panel);border:1px solid {sw_color}30;border-radius:var(--radius-md);padding:18px;margin-top:10px;margin-bottom:12px;">
                <div class="result-grid">
                    <div class="result-item">
                        <div class="r-label">W-Statistic</div>
                        <div class="r-val" style="color:#6fa3ff;">{sw_stat:.4f}</div>
                    </div>
                    <div class="result-item">
                        <div class="r-label">P-Value</div>
                        <div class="r-val" style="color:#f5a623;">{sw_p:.4f}</div>
                    </div>
                    <div class="result-item" style="grid-column:1/-1;">
                        <div class="r-label">Decision</div>
                        <div class="r-val" style="color:{sw_color};font-size:0.88rem;">{sw_decision}</div>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        qq = stats.probplot(data.sample(min(2000,len(data)), random_state=1), dist="norm")
        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(
            x=qq[0][0], y=qq[0][1], mode='markers',
            marker=dict(color=COLORS[0], size=3, opacity=0.5), name='Data'
        ))
        fig_qq.add_trace(go.Scatter(
            x=qq[0][0],
            y=[qq[1][0]*x + qq[1][1] for x in qq[0][0]],
            mode='lines', line=dict(color=COLORS[2], width=2), name='Normal Line'
        ))
        fig_qq.update_layout(**CHART_THEME, height=270,
                              title=dict(text="Q-Q Plot",
                                         font=dict(family="Syne",color="#e8edf5",size=12)))
        fig_qq.update_xaxes(gridcolor="rgba(255,255,255,0.03)")
        fig_qq.update_yaxes(gridcolor="rgba(255,255,255,0.03)")
        st.plotly_chart(fig_qq, use_container_width=True)

# ── PAGE 4: REGRESSION & PREDICTION ──────────────────────────────────────────
def page_regression(df):
    st.markdown("""
        <div class="page-head">
            <div class="page-title">Regression & Prediction</div>
            <div class="page-subtitle">Linear regression model, performance diagnostics, and interactive price estimator</div>
        </div>
    """, unsafe_allow_html=True)

    X = df[['house_size','bed','bath','acre_lot']]
    y = df['price']
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)

    r2   = r2_score(y, preds)
    mae  = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    residuals = y - preds

    tab1, tab2 = st.tabs(["  Model Diagnostics  ", "  Price Predictor  "])

    with tab1:
        k1, k2, k3 = st.columns(3)
        for col, label, val, sub, icon in zip(
            [k1, k2, k3],
            ["R² Score", "Mean Abs Error", "Root Mean Sq Error"],
            [f"{r2:.4f}", f"${mae:,.0f}", f"${rmse:,.0f}"],
            ["variance explained", "avg prediction error", "error magnitude"],
            ["R²", "MAE", "RMSE"]
        ):
            with col:
                st.markdown(f"""
                    <div class="kpi-card">
                        <div class="kpi-icon" style="font-family:'DM Mono',monospace;font-size:10px;">{icon}</div>
                        <div class="kpi-label">{label}</div>
                        <div class="kpi-value">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        with c1:
            samp_idx = np.random.choice(len(y), min(2000,len(y)), replace=False)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=y.iloc[samp_idx], y=preds[samp_idx],
                mode='markers',
                marker=dict(color=COLORS[0], size=4, opacity=0.3),
                name='Predictions'
            ))
            mn, mx = y.min(), y.max()
            fig.add_trace(go.Scatter(
                x=[mn,mx], y=[mn,mx],
                mode='lines',
                line=dict(color=COLORS[2], dash='dash', width=2),
                name='Perfect Fit'
            ))
            fig.update_layout(**CHART_THEME, height=360,
                              title=dict(text="Actual vs Predicted Prices",
                                         font=dict(family="Syne",color="#e8edf5",size=13)),
                              xaxis_title="Actual Price",
                              yaxis_title="Predicted Price")
            fig.update_xaxes(gridcolor="rgba(255,255,255,0.03)")
            fig.update_yaxes(gridcolor="rgba(255,255,255,0.03)")
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            fig = px.histogram(
                residuals.sample(min(3000,len(residuals)), random_state=1),
                nbins=60, marginal="box",
                title="Residual Distribution",
                color_discrete_sequence=[COLORS[3]]
            )
            apply_theme(fig)
            fig.update_traces(opacity=0.75, marker_line_width=0)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        c3, c4 = st.columns(2)

        with c3:
            coef_df = pd.DataFrame({'Feature':X.columns, 'Coefficient':model.coef_})
            coef_df = coef_df.sort_values('Coefficient')
            fig = px.bar(coef_df, x='Coefficient', y='Feature', orientation='h',
                         title="Regression Coefficients",
                         color='Coefficient',
                         color_continuous_scale=[[0,'#ff4d6d'],[0.5,'#0c1220'],[1,'#1a6fff']])
            apply_theme(fig)
            fig.update_traces(marker_line_width=0)
            fig.update_layout(coloraxis_showscale=False)
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c4:
            # ── FIX: manual numpy polyfit trendline — no statsmodels required ──
            sdf = df.sample(min(1500, len(df)), random_state=7)
            x_vals = sdf['house_size'].values.astype(float)
            y_vals = sdf['price'].values.astype(float)
            valid_mask = ~np.isnan(x_vals) & ~np.isnan(y_vals)
            x_clean = x_vals[valid_mask]
            y_clean = y_vals[valid_mask]
            slope, intercept = np.polyfit(x_clean, y_clean, 1)
            x_line = np.array([float(x_clean.min()), float(x_clean.max())])
            y_line = slope * x_line + intercept

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=sdf['house_size'], y=sdf['price'],
                mode='markers',
                marker=dict(color=COLORS[0], size=4, opacity=0.25),
                name='Data'
            ))
            fig.add_trace(go.Scatter(
                x=x_line, y=y_line,
                mode='lines',
                line=dict(color=COLORS[1], width=2.5),
                name='Trend'
            ))
            fig.update_layout(**CHART_THEME, height=360,
                              title=dict(text="Price vs House Size",
                                         font=dict(family="Syne", color="#e8edf5", size=13)),
                              xaxis_title="House Size (sq ft)",
                              yaxis_title="Price ($)")
            fig.update_xaxes(gridcolor="rgba(255,255,255,0.03)")
            fig.update_yaxes(gridcolor="rgba(255,255,255,0.03)")
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown("""
            <div class="sec-head">
                <div class="sec-dot"></div>
                <div class="sec-title">Interactive Price Estimator</div>
                <div class="sec-line"></div>
            </div>
        """, unsafe_allow_html=True)

        pc1, pc2 = st.columns(2)
        with pc1:
            house_size = st.number_input("House Size (sq ft)", 500, 15000, 2000, 100)
            bed = st.selectbox("Bedrooms", list(range(1,9)), index=2)
        with pc2:
            bath = st.selectbox("Bathrooms", list(range(1,8)), index=1)
            acre_lot = st.number_input("Lot Size (acres)", 0.0, 100.0, 0.5, 0.1)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        if st.button("Estimate Market Value", type="primary", use_container_width=True):
            pred = model.predict([[house_size, bed, bath, acre_lot]])[0]
            final = max(0, pred)
            ci_margin = 1.96 * rmse
            st.markdown(f"""
                <div class="pred-reveal">
                    <div class="pred-eyebrow">Estimated Market Value</div>
                    <div class="pred-amount">${final:,.0f}</div>
                    <div class="pred-range">
                        95% confidence range &nbsp;&mdash;&nbsp;
                        ${max(0,final-ci_margin):,.0f} &nbsp;to&nbsp; ${final+ci_margin:,.0f}
                    </div>
                </div>
            """, unsafe_allow_html=True)

            if st.session_state['role'] == "Premium":
                csv = pd.DataFrame({
                    "house_size": [house_size], "bed": [bed], "bath": [bath],
                    "acre_lot": [acre_lot], "predicted_price": [final],
                    "lower_95": [max(0,final-ci_margin)], "upper_95": [final+ci_margin]
                }).to_csv(index=False)
                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                st.download_button(
                    "Download Prediction Report",
                    data=csv,
                    file_name="prediction_report.csv",
                    mime="text/csv"
                )

# ── PAGE 5: PREMIUM ANALYTICS ─────────────────────────────────────────────────
def page_premium(df):
    st.markdown("""
        <div class="page-head">
            <div class="page-title">Premium Analytics</div>
            <div class="page-subtitle">Advanced correlations, heat maps, market segmentation, and multi-dimensional insights</div>
        </div>
    """, unsafe_allow_html=True)

    # ── FIX: use len of the filtered subset, not len(df), so sample never exceeds population ──
    s3_base = df[df['bed'].between(1,6)]
    s3 = s3_base.sample(min(2000, len(s3_base)), random_state=5)

    c1, c2 = st.columns(2)

    with c1:
        corr = df[['price','bed','bath','acre_lot','house_size']].corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns,
            colorscale=[[0,'#ff4d6d'],[0.5,'#0c1220'],[1,'#1a6fff']],
            text=corr.round(2).values,
            texttemplate='%{text}', zmin=-1, zmax=1,
            hovertemplate='%{x} × %{y}: %{z:.3f}<extra></extra>',
        ))
        fig.update_layout(**CHART_THEME, height=400,
                          title=dict(text="Correlation Heatmap",
                                     font=dict(family="Syne",color="#e8edf5",size=13)))
        st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        fig = px.scatter_3d(s3, x='house_size', y='acre_lot', z='price',
                            color='bed', size_max=5, opacity=0.55,
                            title="3D: Size × Lot × Price × Beds",
                            color_continuous_scale=px.colors.sequential.Plasma)
        fig.update_layout(**CHART_THEME, height=400)
        st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)



# ── MAIN ROUTER ───────────────────────────────────────────────────────────────
if not st.session_state['logged_in']:
    login_page()
else:
    df = load_data()
    page = nav_banner()

    if "Data Overview" in page:
        page_data_overview(df)
    elif "Charts" in page:
        page_charts(df)
    elif "Statistics" in page:
        page_statistics(df)
    elif "Regression" in page:
        page_regression(df)
    elif "Premium" in page and st.session_state['role'] == "Premium":
        page_premium(df)
    else:
        page_data_overview(df)