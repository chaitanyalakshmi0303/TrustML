"""Look and feel only: CSS, HTML cards and chart styling."""
from html import escape
import streamlit as st

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&display=swap');
.stApp{background:radial-gradient(circle at 80% -10%,#2b1c63 0,transparent 42%),radial-gradient(circle at 10% 0,#0d2a5c 0,transparent 35%),#070a18;font-family:Sora,sans-serif}
h1,h2,h3,p,label,button{font-family:Sora,sans-serif}
header[data-testid="stHeader"]{background:transparent}
section[data-testid="stSidebar"]{background:#0a0e20;border-right:1px solid #232a4d}
section[data-testid="stSidebar"] [role=radiogroup] label{width:100%;padding:.5rem .8rem;border-radius:10px;transition:background .2s}
section[data-testid="stSidebar"] [role=radiogroup] label:hover{background:#171d3a}
section[data-testid="stSidebar"] [role=radiogroup] label:has(input:checked){background:linear-gradient(90deg,#4c2fb8,#1d4ed8)}
.card{background:rgba(255,255,255,.045);backdrop-filter:blur(14px);border:1px solid rgba(148,163,255,.18);border-radius:16px;padding:1.1rem 1.25rem;margin-bottom:1rem;box-shadow:0 10px 30px rgba(0,0,0,.25);animation:in .35s ease;transition:border-color .2s}
.card:hover{border-color:#7c6cf0}.card h3{margin:0;padding:0;font-size:1.25rem}.card p{margin:.3rem 0 0;color:#aab3d5;font-size:.85rem}
.metric{min-height:9.5rem}.metric b{display:block;font-size:1.9rem;margin-top:.3rem}
.ok{border-left:4px solid #34d399}.warn{border-left:4px solid #fbbf24}
.badge{display:inline-block;padding:.2rem .75rem;border-radius:99px;border:1px solid;font-size:.8rem;margin-right:.4rem}
.good{color:#6ee7b7}.bad{color:#fca5a5}.info{color:#93c5fd}
.brand{display:flex;gap:.8rem;align-items:center}.logo{font-size:1.6rem;padding:.35rem .6rem;border-radius:12px;background:linear-gradient(135deg,#7c3aed,#2563eb)}
[data-testid="stFileUploaderDropzone"]{background:rgba(124,58,237,.08);border:1.5px dashed #7c6cf0;border-radius:16px}
@keyframes in{from{opacity:0;transform:translateY(6px)}}
@media(prefers-reduced-motion:reduce){.card{animation:none}}
</style>"""

def html(markup):
    st.markdown(markup, unsafe_allow_html=True)

def card(title, text, kind=""):
    html(f'<div class="card {kind}"><h3>{escape(title)}</h3><p>{escape(text)}</p></div>')

def metrics(items):
    """items: (icon, title, value, explanation)"""
    for col, (icon, title, value, note) in zip(st.columns(len(items)), items):
        with col:
            html(f'<div class="card metric">{icon} {title}<b>{value}</b><p>{note}</p></div>')

def badge(text, kind):
    return f'<span class="badge {kind}">{escape(text)}</span>'

def chart(fig, title, height=330):
    fig.update_layout(template="plotly_dark", title=title, height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font={"family": "Sora, sans-serif", "color": "#dbe1ff"},
                      margin=dict(l=40, r=25, t=60, b=40), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig)
