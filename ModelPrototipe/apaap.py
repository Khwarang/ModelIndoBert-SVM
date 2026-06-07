# UI Upgrade Pack for YouTube Vibes Analyzer
# Paste the CSS block below near the top of your app.py,
# replacing your current st.markdown(<style>...</style>) section.

FUTURISTIC_CSS = """
<style>
.stApp {
    background: linear-gradient(-45deg,#0f172a,#111827,#1e1b4b,#0f172a);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}

@keyframes gradientBG {
    0% {background-position:0% 50%;}
    50% {background-position:100% 50%;}
    100% {background-position:0% 50%;}
}

[data-testid="stSidebar"]{
    background: rgba(15,23,42,.85);
    backdrop-filter: blur(20px);
}

.title-text{
    font-size:4rem;
    font-weight:900;
    background: linear-gradient(90deg,#8b5cf6,#ec4899,#06b6d4);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

div[data-testid="metric-container"]{
    background: rgba(255,255,255,.08);
    backdrop-filter: blur(20px);
    border:1px solid rgba(255,255,255,.15);
    border-radius:24px;
    box-shadow:0 8px 32px rgba(0,0,0,.25);
    transition:all .3s ease;
}

div[data-testid="metric-container"]:hover{
    transform:translateY(-8px);
    box-shadow:0 0 30px rgba(139,92,246,.35);
}

.hero-card{
    padding:32px;
    border-radius:28px;
    background:rgba(255,255,255,.08);
    backdrop-filter:blur(20px);
    border:1px solid rgba(255,255,255,.1);
}

.glass-card{
    padding:20px;
    border-radius:24px;
    background:rgba(255,255,255,.06);
    backdrop-filter:blur(18px);
    border:1px solid rgba(255,255,255,.08);
}
</style>
"""
