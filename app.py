"""Seedhe Maut Memory: Streamlit front end for the existing RAG pipeline.

Everything lives in this one file. It reads the same embeddings.joblib and talks
to the same Ollama models (bge-m3 for embeddings, llama3.2:3b for answers) that
process_incoming.py uses. No other project file is imported or modified.

Run from the project folder:  streamlit run app.py
"""
import base64
import html
import io
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

try:  # Pillow ships with Streamlit; used only to shrink your logo/photo
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover
    Image = ImageOps = None

# ---- Same endpoints, models and data file as process_incoming.py -------------
EMBED_URL = "http://localhost:11434/api/embed"
GENERATE_URL = "http://localhost:11434/api/generate"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "llama3.2:3b"
EMBEDDINGS_FILE = "embeddings.joblib"

REQUIRED_COLUMNS = {"title", "start", "end", "text", "embedding", "chunk_id"}
COLS = ["chunk_id", "title", "start_timestamp", "end_timestamp", "text"]
PAGES = ["Home", "Ask AI", "Timestamp Explorer", "Bar Breakdown", "About"]
SUGGESTIONS = [
    "Where did Seedhe Maut talk about money?",
    "Find lyrics related to fame.",
    "Which songs mention success?",
    "Where do they talk about Delhi?",
]

# One colour per Delhi Metro line. Each song gets a line colour, each page gets one too.
PALETTE = ["#f0364f", "#ffc20e", "#2f8fe0", "#3dbb61", "#9b5de5", "#f06aa0", "#f58a2a"]
# Palette: "maut" red for Home, Delhi sodium-lamp amber, metro blue, violet and green for the rest.
PAGE_ACCENT = {"Home": "#ff3b2f", "Ask AI": "#ffb703", "Timestamp Explorer": "#3b9cff", "Bar Breakdown": "#a66bff", "About": "#3dd68c"}
PAGE_ICON = {"Home": ":material/home:", "Ask AI": ":material/chat:",
             "Timestamp Explorer": ":material/search:", "Bar Breakdown": ":material/graphic_eq:", "About": ":material/info:"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}
ASSET_DIRS = ("", "images", "assets", "photos", "static", "img", "media")
PHOTO_HINTS = ("duo", "seedhe", "maut", "photo", "hero", "band", "group", "cover", "sm")
VOLUME_JS = ("<script>const f=()=>{try{window.parent.document.querySelectorAll('audio').forEach(a=>"
             "{if(!a.dataset.sm){a.dataset.sm='1';a.volume=0.3;}})}catch(e){}};[300,1200].forEach(t=>setTimeout(f,t));</script>")

def find_assets():
    """Finds your logo and duo photo by scanning the project folder (and images/, assets/, photos/ ...).
    Logo: any image with 'logo' in its name. Photo: a name like seedhe_maut, duo, photo, or the only other image."""
    found, seen = [], set()
    for base in dict.fromkeys([Path.cwd(), Path(__file__).resolve().parent]):
        for folder in ASSET_DIRS:
            d = base / folder
            if d.is_dir():
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() in IMG_EXT and f.resolve() not in seen:
                        seen.add(f.resolve())
                        found.append(f)
    logo = next((f for f in found if "logo" in f.stem.lower()), None)
    rest = [f for f in found if f != logo]
    photo = next((f for f in rest if any(h in f.stem.lower() for h in PHOTO_HINTS)), None)
    if photo is None and len(rest) == 1:
        photo = rest[0]
    return {"logo": logo, "photo": photo}


_assets_on_disk = find_assets()
st.set_page_config(page_title="Seedhe Maut Memory",
                   page_icon=str(_assets_on_disk["logo"]) if _assets_on_disk["logo"] else "🎙️", layout="wide",
                   initial_sidebar_state="collapsed")


class BackendError(Exception):
    """A problem the user can act on (Ollama down, file missing, model missing)."""


# =============================================================================
# Backend: same logic as process_incoming.py, without its top-level input()
# =============================================================================
def clean_title(title):
    """Display-only cleanup. The data on disk is never changed."""
    t = re.sub(r"(\.mp3)?\.json$|\.mp3$", "", str(title), flags=re.I)
    return re.sub(r"^Seedhe Maut\s*-\s*", "", t).strip()


def seconds_to_timestamp(seconds):  # same format as process_incoming.py
    seconds = float(seconds)
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


@st.cache_resource(show_spinner=False)
def load_data():
    path = next((p for p in (Path(EMBEDDINGS_FILE), Path(__file__).resolve().parent / EMBEDDINGS_FILE)
                 if p.exists()), None)
    if path is None:
        raise BackendError(f"{EMBEDDINGS_FILE} was not found. Start Streamlit from your project folder, "
                           "or run preprocess_json.py first, which creates this file.")
    try:
        df = joblib.load(path)
    except Exception as e:
        raise BackendError(f"{path.name} could not be read: {e}")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise BackendError(f"{path.name} is missing columns: {', '.join(sorted(missing))}.")
    df = df.reset_index(drop=True).copy()
    df["title"] = df["title"].map(clean_title)
    df["start_timestamp"] = df["start"].map(seconds_to_timestamp)
    df["end_timestamp"] = df["end"].map(seconds_to_timestamp)
    mat = np.vstack(df["embedding"].to_list()).astype("float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return df, mat / norms  # unit vectors: dot product equals cosine similarity


def _post(url, payload, timeout):
    try:
        r = requests.post(url, json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError:
        raise BackendError("Can't reach Ollama at localhost:11434. Start it with `ollama serve`, then try again.")
    except requests.exceptions.Timeout:
        raise BackendError("Ollama took too long to answer. Check that the model is loaded, then try again.")
    try:
        data = r.json()
    except ValueError:
        raise BackendError(f"Ollama sent an unreadable reply (HTTP {r.status_code}).")
    if isinstance(data, dict) and data.get("error"):
        raise BackendError(f"Ollama error: {data['error']}. If a model is missing, run `ollama pull {payload['model']}`.")
    return data


def create_embedding(text_list):
    data = _post(EMBED_URL, {"model": EMBED_MODEL, "input": text_list}, 60)
    if "embeddings" not in data:
        raise BackendError("Ollama did not return embeddings. Check that bge-m3 is installed.")
    return data["embeddings"]


def inference(prompt):
    data = _post(GENERATE_URL, {"model": LLM_MODEL, "prompt": prompt, "stream": False}, 300)
    answer = str(data.get("response", "")).strip()
    if not answer:
        raise BackendError("The model returned an empty answer. Try rephrasing the question.")
    return answer


def semantic_rank(query, k):
    df, mat = load_data()
    q = np.asarray(create_embedding([query])[0], dtype="float32")
    q = q / (np.linalg.norm(q) or 1)
    sims = mat @ q
    idx = np.argsort(sims)[::-1][:k]
    out = df.iloc[idx][COLS].copy()
    out["similarity"] = sims[idx]
    return out.reset_index(drop=True)


def find_timestamp_matches(query, mode="Keyword", top_k=20):
    """Timestamp Explorer backend. Keyword = text search, Semantic = bge-m3 similarity."""
    query = query.strip()
    if mode == "Semantic":
        return semantic_rank(query, top_k)
    df, _ = load_data()
    low = df["text"].astype(str).str.lower()
    q = query.lower()
    terms = [q]
    mask = low.str.contains(q, regex=False).to_numpy()
    if not mask.any():  # no exact phrase: fall back to rows containing every word
        terms = re.findall(r"\w+", q)
        mask = (np.logical_and.reduce([low.str.contains(w, regex=False).to_numpy() for w in terms])
                if terms else np.zeros(len(df), dtype=bool))
    out = df[mask].copy()
    if out.empty:
        return out[COLS]
    out["hits"] = sum(low[mask].str.count(re.escape(t)) for t in terms)
    out = out.sort_values(["hits", "title", "start"], ascending=[False, True, True]).head(top_k)
    return out[COLS].reset_index(drop=True)


def _chunks_json(records):
    return json.dumps([{"title": r["title"], "chunk_id": int(r["chunk_id"]), "text": str(r["text"]).strip(),
                        "start": r["start_timestamp"], "end": r["end_timestamp"]} for r in records],
                      ensure_ascii=False)


def ask_ai(question, k=5):
    """Ask AI backend: retrieve top chunks (as process_incoming.py does), then generate."""
    sources = semantic_rank(question, k)
    prompt = f'''You are a research assistant for the songs of Seedhe Maut. Below are lyric chunks retrieved from the song dataset. Each has a song title, a chunk id, English text (machine-translated from the Hindi audio, so wording can be imperfect), and start and end times in MM:SS.

{_chunks_json(sources.to_dict("records"))}

----------------------
Question: "{question}"

Rules:
- Answer only this question, using only the chunks above.
- For each point, name the song title and the start-end timestamp of the chunk it comes from.
- If the chunks do not answer the question, say so plainly. Do not guess and do not use outside knowledge about the songs.
- Never invent lyrics, titles, timestamps or links.
- If the question is not about Seedhe Maut songs or their lyrics, politely say you can only answer questions about Seedhe Maut songs and their lyrics.
- Keep the answer short.'''
    return inference(prompt), sources


def bar_breakdown_ai(question, selected_lyric=None, anchor_chunk_id=None):
    """Bar Breakdown backend: grounded explanation from retrieved chunks."""
    df, _ = load_data()
    probe = (selected_lyric or question).strip()
    frames = []
    if anchor_chunk_id is not None:
        a = df[df["chunk_id"] == anchor_chunk_id]
        if not a.empty:  # the picked passage plus its neighbours in the same song
            ids = {anchor_chunk_id - 1, anchor_chunk_id, anchor_chunk_id + 1}
            near = df[(df["title"] == a.iloc[0]["title"]) & df["chunk_id"].isin(ids)].sort_values("start")
            frames.append(near[COLS].assign(similarity=np.nan))
    frames.append(semantic_rank(probe, 4))
    sources = pd.concat(frames).drop_duplicates("chunk_id").reset_index(drop=True)
    lyric = (selected_lyric or "").strip() or "(none given, the user asked a general question)"
    prompt = f'''You explain lyrics by Seedhe Maut. Use ONLY the material below.

Lyric to explain:
"""{lyric}"""

User question: {question}

Retrieved context chunks (English text machine-translated from Hindi audio):
{_chunks_json(sources.to_dict("records"))}

Answer with these headings, leaving out any heading the context does not support:
**Literal meaning**
**Metaphors and wordplay**
**References**
**Deeper interpretation**
**Limits** (what the context does not tell you)

Rules:
- Ground every claim in the lyric or the chunks. Quote only short phrases.
- The text is a translation, so Hindi wordplay may be lost. Say so when wordplay cannot be judged from it.
- Never invent references, meanings, songs, lyrics or timestamps.
- If the context is not enough, say: "The retrieved context isn't enough to explain this."'''
    return inference(prompt), sources


# =============================================================================
# Theme and CSS
# =============================================================================
THEMES = {
    "dark": {"BG": "#070605", "SURFACE": "#131110", "LINE": "#2a2523", "TEXT": "#f1ece2",
             "MUTED": "#9b938a", "INK": "var(--accent)", "GLOW": "rgba(255,59,47,.07)", "GRAIN": ".07"},
    "light": {"BG": "#efe8da", "SURFACE": "#e5ddcb", "LINE": "#cbbfa9", "TEXT": "#151210",
              "MUTED": "#6a6258", "INK": "color-mix(in srgb,var(--accent) 60%,#000)", "GLOW": "rgba(255,59,47,.12)", "GRAIN": ".12"},
}

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Familjen+Grotesk:wght@400;500;600&display=swap');
:root{--bg:__BG__;--surface:__SURFACE__;--line:__LINE__;--text:__TEXT__;--muted:__MUTED__;--accent:__ACCENT__;--ink:__INK__;
--disp:'Anton','Bebas Neue','Arial Narrow',Impact,sans-serif;--body:'Familjen Grotesk','Helvetica Neue',Arial,sans-serif;--ease:cubic-bezier(.2,.8,.2,1)}
html{scroll-behavior:smooth}
html,body,.stApp{background:var(--bg)!important;color:var(--text);font-family:var(--body)}
.stApp::before{content:"";position:fixed;inset:-20%;z-index:0;pointer-events:none;
background:radial-gradient(40% 35% at 18% 22%,__GLOW__,transparent 70%),radial-gradient(35% 30% at 82% 78%,__GLOW__,transparent 70%);
animation:drift 45s ease-in-out infinite alternate}
@keyframes drift{to{transform:translate3d(6%,4%,0) scale(1.08)}}
.stApp::after{content:"";position:fixed;top:0;left:0;right:0;height:3px;z-index:1000;pointer-events:none;
background:linear-gradient(90deg,#e4002b 0 14.28%,#ffc20e 0 28.56%,#0b6cb5 0 42.84%,#2fa84f 0 57.12%,#7a3e9d 0 71.4%,#e7568a 0 85.68%,#f58220 0)}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:__GRAIN__;
background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.8' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E")}
header[data-testid="stHeader"]{background:transparent;pointer-events:none}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
[data-testid="stMainBlockContainer"]{position:relative;z-index:1;max-width:1240px;padding:1.3rem 2rem 7rem}
.stApp,[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,label,button,input,textarea{font-family:var(--body)}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p,[data-testid="stCaptionContainer"]{color:var(--text)}
[data-testid="stCaptionContainer"] *{color:var(--muted)}
/* ---------- type ---------- */
.ln{display:block;overflow:hidden;padding:.03em 0 .02em}
.ln>span{display:block;animation:lineup 1s var(--ease) both}
.ln:nth-child(2)>span{animation-delay:.12s}
@keyframes lineup{from{transform:translateY(108%)}}
.hero{padding:2.2rem 0 1.4rem}
.h-display{font-family:var(--disp);font-size:clamp(3rem,11.5vw,10.5rem)!important;line-height:.9;margin:0;text-transform:uppercase;font-weight:400}
.h-display .dot{color:var(--accent);font-weight:400}
.h-sec{font-family:var(--disp);font-size:clamp(2.6rem,7vw,5.6rem);line-height:.95;margin:.5rem 0 .6rem;text-transform:uppercase;font-weight:400}
.lede{font-size:clamp(1.1rem,1.7vw,1.5rem);line-height:1.45;max-width:30em;margin:.2rem 0 .8rem}
.sub,.facts,.note{color:var(--muted);max-width:44em;line-height:1.5;margin:.2rem 0}
.facts b{color:var(--text);font-weight:600}
.kicker{color:var(--muted);font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;margin:1.6rem 0 .3rem}
.sec{display:flex;justify-content:space-between;align-items:baseline;gap:1rem;border-top:1px solid var(--line);padding-top:.8rem;margin:2.6rem 0 1rem}
.sec b{font-family:var(--disp);font-size:2rem;letter-spacing:.02em;font-weight:400;text-transform:uppercase}
.sec span{color:var(--muted);font-size:.78rem;letter-spacing:.14em;text-transform:uppercase}
mark{background:var(--accent);color:#0a0a0a;padding:0 .12em}
/* ---------- header ---------- */
.st-key-nav{border-bottom:1px solid var(--line);padding-bottom:.9rem}
.st-key-nav button{background:transparent!important;border:1px solid var(--line)!important;border-radius:0!important;color:var(--text)!important;
box-shadow:none!important;min-height:40px;font-size:.78rem;letter-spacing:.12em;text-transform:uppercase;transition:background .2s,color .2s,border-color .2s}
.st-key-nav button:hover{background:var(--text)!important;color:var(--bg)!important;border-color:var(--text)!important;transform:none}
.st-key-nav .st-key-brandc button{background-color:transparent!important;background-image:var(--logo)!important;background-repeat:no-repeat!important;background-position:left center!important;
background-size:auto 44px!important;border:none!important;height:52px;padding:0 0 0 var(--logo-w)!important;justify-content:flex-start;min-width:0;text-transform:none}
.st-key-nav .st-key-brandc button p{font-family:var(--disp)!important;font-size:1.45rem!important;letter-spacing:.04em;color:var(--text)!important;white-space:nowrap;transition:color .2s}
.st-key-nav .st-key-brandc button:hover{background-color:transparent!important}
.st-key-nav .st-key-brandc button:hover p{color:var(--accent)!important}
.st-key-nav .st-key-mus_on button{border-color:var(--accent)!important;color:var(--ink)!important;box-shadow:0 0 0 1px var(--accent),0 0 18px -4px var(--accent)!important}
.st-key-nav .st-key-mus_on button:hover{color:var(--bg)!important}
[data-testid="stPopoverBody"]{background:var(--surface)!important;border:1px solid var(--line)!important;border-radius:0!important}
.st-key-audiohost{display:none}
@media (max-width:760px){
.st-key-nav [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:.4rem!important}
.st-key-nav [data-testid="stColumn"]{min-width:0!important}
.st-key-nav .st-key-mus_off button p,.st-key-nav .st-key-mus_on button p,.st-key-nav .st-key-themec button p,.st-key-nav .st-key-menuc button p{display:none}
.st-key-nav .st-key-brandc button p{font-size:1.1rem!important}
[data-testid="stMainBlockContainer"]{padding:1rem 1rem 7rem}
.strip-wrap,.eqdeco{display:none}}
/* ---------- menu view ---------- */
.st-key-menuview{padding:.6rem 0 2rem}
.st-key-menuview button{background:transparent!important;border:none!important;box-shadow:none!important;border-radius:0!important;height:auto;min-height:0;
padding:.02em 0!important;justify-content:flex-start;transition:transform .35s var(--ease)}
.st-key-menuview button p{font-family:var(--disp)!important;font-size:clamp(2.8rem,11vw,8.5rem)!important;line-height:1;text-transform:uppercase;color:var(--text)!important;transition:color .25s}
.st-key-menuview button:hover{transform:translateX(18px)}
.st-key-menuview button:hover p,.st-key-menuview button[kind="primary"] p,.st-key-menuview [data-testid="stBaseButton-primary"] p{color:var(--accent)!important}
.st-key-menuview button[kind="primary"],.st-key-menuview [data-testid="stBaseButton-primary"]{background:transparent!important;border:none!important}
[class*="st-key-menu_"]{animation:menuin .7s var(--ease) both}
.st-key-menu_0{animation-delay:.03s}.st-key-menu_1{animation-delay:.08s}.st-key-menu_2{animation-delay:.13s}.st-key-menu_3{animation-delay:.18s}.st-key-menu_4{animation-delay:.23s}
@keyframes menuin{from{opacity:0;transform:translateX(60px)}}
/* ---------- hero ---------- */
.photo{position:relative;overflow:hidden;aspect-ratio:4/3;background:var(--surface);border:1px solid var(--line)}
.photo img{width:100%;height:100%;object-fit:cover;object-position:center 22%;display:block;filter:grayscale(1) contrast(1.12);transition:filter .6s var(--ease),transform 1.2s var(--ease)}
.photo::after{content:"";position:absolute;inset:0;background:var(--accent);mix-blend-mode:multiply;opacity:.55;transition:opacity .6s ease;pointer-events:none}
.photo:hover::after{opacity:0}.photo:hover img{filter:none;transform:scale(1.05)}
.photo .cap{position:absolute;left:0;bottom:0;z-index:2;background:var(--bg);color:var(--text);padding:.45rem .8rem;font-size:.72rem;letter-spacing:.14em;text-transform:uppercase}
.photo-ph{aspect-ratio:4/3;border:1px solid var(--line);background:var(--surface);display:flex;flex-direction:column;justify-content:center;gap:.2rem;padding:1.5rem;
font-family:var(--disp);font-size:clamp(2.6rem,5vw,4.6rem);line-height:.95}
.photo-ph small{font-family:var(--body);font-size:.9rem;color:var(--muted);margin-top:1rem;line-height:1.4}
.wave{position:relative;display:flex;align-items:center;gap:3px;height:150px;margin:1.6rem 0 .4rem}
.wave i{flex:1;min-width:2px;height:var(--h);background:var(--c,var(--text));opacity:.92;transform-origin:center;
animation:rise .8s var(--ease) var(--d) both,breathe 3.4s ease-in-out calc(var(--d) + 1.2s) infinite alternate;transition:filter .15s}
.wave i:hover{filter:brightness(1.45);animation-play-state:paused}
.wave::after{content:"";position:absolute;top:0;bottom:0;left:0;width:2px;background:var(--accent);animation:scan 18s linear infinite}
@keyframes rise{from{transform:scaleY(.04);opacity:0}}
@keyframes breathe{to{transform:scaleY(.82)}}
@keyframes scan{to{left:100%}}
.marquee{overflow:hidden;border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin:1.2rem 0;padding:.55rem 0;white-space:nowrap}
.marquee .track{display:inline-flex;animation:marq 70s linear infinite}
.marquee:hover .track{animation-play-state:paused}
.marquee span{font-family:var(--disp);font-size:1.2rem;letter-spacing:.06em;color:var(--muted);margin-right:2.4rem;text-transform:uppercase;transition:color .2s}
.marquee span:hover{color:var(--text)}
.marquee span::before{content:"";display:inline-block;width:.5em;height:.5em;border-radius:50%;background:var(--c);margin-right:.7rem}
@keyframes marq{to{transform:translateX(-50%)}}
/* ---------- archive ---------- */
.st-key-chips [role="radiogroup"]{flex-wrap:wrap;gap:.5rem!important}
.st-key-chips label{margin:0!important;padding:.35rem .9rem;border:1px solid var(--line);border-radius:999px;cursor:pointer;transition:background .2s,border-color .2s}
.st-key-chips label>div:first-child{display:none}
.st-key-chips label:hover{border-color:var(--text)}
.st-key-chips label:has(input:checked){background:var(--text);border-color:var(--text)}
.st-key-chips label:has(input:checked) p{color:var(--bg)!important}
.st-key-chips label p{font-size:.85rem;letter-spacing:.04em}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px;margin-top:.6rem}
.tile{position:relative;aspect-ratio:1/1;background:var(--surface);border:1px solid var(--line);padding:1rem;display:flex;flex-direction:column;justify-content:space-between;overflow:hidden;
color:var(--text);transition:background .35s var(--ease),color .35s var(--ease),border-color .35s ease;animation:tilein .7s var(--ease) calc(var(--i) * 55ms) both}
@keyframes tilein{from{opacity:0;transform:translateY(26px)}}
.tile .no{font-size:.75rem;letter-spacing:.14em;color:var(--muted);transition:color .35s}
.tile .bars{display:flex;align-items:flex-end;gap:3px;height:76px}
.tile .bars i{flex:1;height:var(--h);background:var(--c);transform-origin:bottom;transition:background .35s,transform .5s var(--ease)}
.tile .tt{font-family:var(--disp);font-size:1.55rem;line-height:1;letter-spacing:.02em;text-transform:uppercase;margin-top:.8rem}
.tile .meta{font-size:.78rem;color:var(--muted);margin-top:.35rem;transition:color .35s}
.tile:hover{background:var(--c);border-color:var(--c);color:#0a0a0a}
.tile:hover .bars i{background:#0a0a0a;transform:scaleY(1.12)}
.tile:hover .no,.tile:hover .meta{color:#0a0a0a}
/* ---------- cards ---------- */
.card{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--c,var(--accent));padding:1rem 1.15rem;margin:.7rem 0;
animation:fade .35s ease both;transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease}
.card:hover{transform:translateY(-2px);border-color:var(--c,var(--accent));box-shadow:0 14px 34px -16px var(--c,var(--accent))}
@keyframes fade{from{opacity:0}}
.card .top{display:flex;justify-content:space-between;align-items:baseline;gap:.8rem;flex-wrap:wrap}
.song{font-family:var(--disp);font-size:1.4rem;letter-spacing:.02em;text-transform:uppercase}
.song::before{content:"";display:inline-block;width:.55em;height:.55em;border-radius:50%;background:var(--c,var(--accent));margin-right:.55rem;vertical-align:.08em}
.stamp{font-variant-numeric:tabular-nums;color:var(--ink);border:1px solid var(--line);padding:.1rem .55rem;font-size:.92rem;transition:background .2s,color .2s,border-color .2s}
.card:hover .stamp{background:var(--c,var(--accent));color:#0a0a0a;border-color:var(--c,var(--accent))}
.score{color:var(--muted);font-size:.85rem;margin-left:.6rem}
.lyric{margin:.6rem 0 0;line-height:1.55;font-size:1.02rem;max-width:62em}
.card p{margin:0}
.rel{height:2px;background:var(--line);margin-top:.8rem}.rel b{display:block;height:100%;background:var(--accent)}
/* ---------- page heads ---------- */
.page-head{display:flex;justify-content:space-between;align-items:flex-end;gap:1.5rem;border-bottom:1px solid var(--line);padding-bottom:1.1rem;margin:.8rem 0 1rem}
.strip-wrap{position:relative;overflow:hidden;flex:0 0 min(34%,380px);height:130px;border:1px solid var(--line)}
.strip-wrap img{width:100%;height:100%;object-fit:cover;object-position:center 22%;display:block;filter:grayscale(1) contrast(1.1);transition:filter .5s ease,transform .6s ease}
.strip-wrap::after{content:"";position:absolute;inset:0;background:var(--accent);mix-blend-mode:multiply;opacity:.55;transition:opacity .5s ease;pointer-events:none}
.page-head:hover .strip-wrap::after{opacity:.1}.page-head:hover .strip-wrap img{filter:grayscale(.2);transform:scale(1.04)}
.eqdeco{display:flex;align-items:flex-end;gap:4px;height:90px;flex:0 0 auto}
.eqdeco i{width:6px;height:var(--h);background:var(--accent);transform-origin:bottom;animation:eq 1.2s ease-in-out var(--d) infinite}
/* ---------- loader ---------- */
.loading{display:flex;align-items:center;gap:.8rem;color:var(--muted);padding:.8rem 0}
.eq{display:inline-flex;gap:3px;align-items:center;height:22px}
.eq i{width:3px;height:100%;background:var(--accent);animation:eq .9s ease-in-out infinite}
.eq i:nth-child(2){animation-delay:.15s}.eq i:nth-child(3){animation-delay:.3s}.eq i:nth-child(4){animation-delay:.45s}.eq i:nth-child(5){animation-delay:.6s}
@keyframes eq{0%,100%{transform:scaleY(.25)}50%{transform:scaleY(1)}}
/* ---------- widgets ---------- */
.stButton button,[data-testid="stFormSubmitButton"] button{background:var(--surface);color:var(--text);border:1px solid var(--line);border-radius:0;font-family:var(--body);font-weight:600;
transition:border-color .18s,color .18s,transform .18s,box-shadow .18s,background .18s}
.stButton button p,[data-testid="stFormSubmitButton"] button p{color:inherit}
.stButton button:hover,[data-testid="stFormSubmitButton"] button:hover{border-color:var(--accent);color:var(--ink);transform:translateY(-1px);box-shadow:0 8px 20px -12px var(--accent)}
button[kind="primary"],button[kind="primaryFormSubmit"],[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--accent)!important;color:#0a0a0a!important;border-color:var(--accent)!important}
button:focus-visible{outline:2px solid var(--accent)!important;outline-offset:2px}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"],[data-baseweb="select"]>div{background:var(--surface)!important;border-color:var(--line)!important;border-radius:0!important}
[data-baseweb="input"]:focus-within,[data-baseweb="textarea"]:focus-within{border-color:var(--accent)!important;box-shadow:0 0 0 1px var(--accent)}
input,textarea{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important}
[data-baseweb="popover"] ul{background:var(--surface)!important}[data-baseweb="popover"] li{color:var(--text)!important}
[data-testid="stBottom"],[data-testid="stBottom"]>div{background:var(--bg)!important}
[data-testid="stChatInput"]{background:var(--surface)!important;border:1px solid var(--line)!important;border-radius:0!important}
[data-testid="stChatInput"] textarea{background:transparent!important}
[data-testid="stAlert"]{background:var(--surface);border:1px solid var(--line);border-radius:0}
[data-testid="stAlert"] *{color:var(--text)!important}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:0;background:transparent}
[data-testid="stChatMessageAvatarUser"],[data-testid="stChatMessageAvatarAssistant"]{display:none}
[data-testid="stChatMessage"]{background:transparent;padding:1rem 0;border-top:1px solid var(--line)}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p{font-family:var(--disp);font-size:1.6rem;letter-spacing:.02em;line-height:1.15;text-transform:uppercase}
.st-key-answer{border-left:3px solid var(--accent);padding:.2rem 0 .2rem 1.1rem;margin:.6rem 0}
/* ---------- about ---------- */
.member{padding:1.2rem 1.3rem}
.member .song{font-size:2.4rem}
.member .meta{color:var(--muted);margin:.3rem 0 .7rem;line-height:1.5}
.story{max-width:46em;line-height:1.7;font-size:1.05rem}
.story p{margin:.7rem 0}
.tl{border-left:2px solid var(--line);margin:1rem 0 1.6rem 7px}
.tl-item{position:relative;padding:0 0 1.3rem 1.5rem}
.tl-item::before{content:"";position:absolute;left:-8px;top:.45rem;width:14px;height:14px;border-radius:50%;background:var(--c);box-shadow:0 0 0 4px var(--bg);transition:transform .2s ease}
.tl-item:hover::before{transform:scale(1.35)}
.tl-year{font-family:var(--disp);font-size:1.6rem;letter-spacing:.03em;line-height:1;transition:color .2s ease}
.tl-item:hover .tl-year{color:var(--c)}
.tl-item p{margin:.3rem 0 0;max-width:44em;line-height:1.55}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:.9rem;margin:.6rem 0 1.4rem}
.grid .card{margin:0}
.grid .song{font-size:1.25rem}
.grid .sub{margin:.4rem 0 0}
/* ---------- footer ---------- */
.foot{border-top:1px solid var(--line);margin-top:3.5rem;padding-top:1rem;display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;color:var(--muted);font-size:.8rem;letter-spacing:.04em}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>"""


def inject_css():
    css = CSS.replace("__ACCENT__", PAGE_ACCENT.get(st.session_state.page, "#ff3b2f"))
    for key, val in THEMES[st.session_state.theme].items():
        css = css.replace(f"__{key}__", val)
    a = image_assets()
    use = a["logo"]
    if use and ((st.session_state.theme == "dark" and a["tone"] == "dark") or (st.session_state.theme == "light" and a["tone"] == "light")):
        use = a["logo_inv"] or use  # a single-colour logo that would vanish on this background gets inverted
    logo_css = (f':root{{--logo:url("{use}");--logo-w:{44 * a["aspect"] + 14:.0f}px}}' if use else ":root{--logo:none;--logo-w:0px}")
    st.markdown(css.replace("</style>", logo_css + "</style>"), unsafe_allow_html=True)


# =============================================================================
# UI helpers
# =============================================================================
def highlight(escaped, query):
    q = html.escape((query or "").strip())
    if not q:
        return escaped
    pats = [re.escape(q)]
    if not re.search(pats[0], escaped, re.I):
        pats = [re.escape(w) for w in re.findall(r"\w{2,}", q)]
    if not pats:
        return escaped
    return re.sub("(" + "|".join(pats) + ")", r"<mark>\1</mark>", escaped, flags=re.I)


def cards_html(records, query=None, score=False):
    out = []
    for r in records:
        text = html.escape(str(r["text"]).strip())
        if query:
            text = highlight(text, query)
        sim, rel, tag = r.get("similarity"), "", ""
        if score and sim is not None and not pd.isna(sim):
            tag = f'<span class="score">match {sim:.2f}</span>'
            rel = f'<div class="rel"><b style="width:{max(0, min(1, float(sim))) * 100:.0f}%"></b></div>'
        out.append(f'<div class="card" style="--c:{color_map().get(r["title"], "var(--accent)")}"><div class="top"><span class="song">{html.escape(str(r["title"]))}</span>'
                   f'<span><span class="stamp">{r["start_timestamp"]} to {r["end_timestamp"]}</span>{tag}</span></div>'
                   f'<p class="lyric">{text}</p>{rel}</div>')
    return "".join(out)


def show_loader(message):
    ph = st.empty()
    ph.markdown('<div class="loading"><span class="eq"><i></i><i></i><i></i><i></i><i></i></span>'
                f'{html.escape(message)}</div>', unsafe_allow_html=True)
    return ph


def heading(title, sub):
    photo = image_assets()["photo"]
    if photo:
        side = f'<div class="strip-wrap"><img src="{photo}" alt=""></div>'
    else:
        side = '<div class="eqdeco" aria-hidden="true">' + "".join(
            f'<i style="--h:{h}%;--d:{k * 90}ms"></i>' for k, h in enumerate([40, 70, 100, 55, 85, 35, 95, 60, 45, 75])) + "</div>"
    st.markdown(f'<div class="page-head"><div><div class="h-sec" role="heading" aria-level="2"><span class="ln"><span>{html.escape(title)}</span></span></div>'
                f'<p class="sub">{html.escape(sub)}</p></div>{side}</div>', unsafe_allow_html=True)


def go(page):
    st.session_state.page = page
    st.session_state.menu_open = False


def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"


def send_to_breakdown(chunk_id, text):
    st.session_state.bb_lyric = text
    st.session_state.bb_anchor = {"chunk_id": int(chunk_id), "text": text}
    st.session_state.bb_result = None
    st.session_state.page = "Bar Breakdown"


@st.cache_resource(show_spinner=False)
def color_map():
    df, _ = load_data()
    return {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(sorted(df["title"].unique()))}


def _encode(path, max_side, fmt):
    """Shrinks an image for the page. Returns a dict: uri, inv (colour-inverted copy, for logos), tone, opaque, aspect."""
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    out = {"uri": None, "inv": None, "tone": "mixed", "opaque": True, "aspect": 1.0}
    if Image is None:
        ext = path.suffix.lower().strip(".")
        out["uri"] = out["inv"] = f"data:image/{'jpeg' if ext == 'jpg' else ext};base64," + base64.b64encode(path.read_bytes()).decode()
        return out
    im = ImageOps.exif_transpose(Image.open(path))
    im.thumbnail((max_side, max_side))
    out["aspect"] = im.width / max(im.height, 1)

    def enc(img):
        buf = io.BytesIO()
        img.save(buf, format=fmt, **({"quality": 80, "optimize": True} if fmt == "JPEG" else {}))
        return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()

    if fmt == "JPEG":
        out["uri"] = enc(im.convert("RGB"))
        return out
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=float) / 255
    out["opaque"] = bool(arr[..., 3].min() > 0.95)
    mask = arr[..., 3] > 0.2
    if mask.sum() > 10 and not out["opaque"]:
        rgb = arr[..., :3][mask]
        lum = float((0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]).mean())
        sat = float((rgb.max(1) - rgb.min(1)).mean())
        if sat < 0.25:
            out["tone"] = "light" if lum > 0.72 else "dark" if lum < 0.28 else "mixed"
    r, g, b, a = rgba.split()
    inverted = Image.merge("RGBA", (*ImageOps.invert(Image.merge("RGB", (r, g, b))).split(), a))
    out["uri"], out["inv"] = enc(rgba), enc(inverted)
    return out


@st.cache_resource(show_spinner=False)
def image_assets():
    found = find_assets()
    out = {"logo": None, "logo_inv": None, "tone": "mixed", "opaque": False, "aspect": 1.0, "photo": None}
    try:
        if found["logo"]:
            lg = _encode(found["logo"], 240, "PNG")
            out.update(logo=lg["uri"], logo_inv=lg["inv"], tone=lg["tone"], opaque=lg["opaque"], aspect=lg["aspect"])
        if found["photo"]:
            out["photo"] = _encode(found["photo"], 1000, "JPEG")["uri"]
    except Exception:  # a broken image must never break the app
        pass
    return out


def find_audio_files():
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        d = base / "audios"  # the folder video_to_mp3.py writes to
        if d.is_dir():
            files = sorted(d.glob("*.mp3"))
            if files:
                return files
    return []


@st.cache_data(show_spinner=False)
def read_audio(path_str):
    return Path(path_str).read_bytes()


def music_controls(files):
    """Contents of the Music popover."""
    if not files:
        st.markdown('<p class="note">Add MP3 files to an audios folder next to app.py and your songs will play here.</p>',
                    unsafe_allow_html=True)
        return
    names = {str(f): clean_title(f.stem) for f in files}
    st.toggle("Play music", key="music_on")
    st.selectbox("Track", list(names), format_func=names.get, key="music_track")
    st.markdown('<p class="note">Loops quietly in the background. Use the toggle to stop it.</p>', unsafe_allow_html=True)


def music_host(files):
    """Hidden audio element. It lives outside the popover so it keeps playing when the popover closes or the page changes."""
    with st.container(key="audiohost"):
        if not (files and st.session_state.get("music_on")):
            return
        pick = st.session_state.get("music_track")
        pick = pick if pick in {str(f) for f in files} else str(files[0])
        try:
            data = read_audio(pick)
            try:
                st.audio(data, format="audio/mpeg", loop=True, autoplay=True)
            except TypeError:  # older Streamlit without loop/autoplay
                st.audio(data, format="audio/mpeg")
            components.html(VOLUME_JS, height=0)
        except Exception as e:
            st.toast(f"Could not play this track: {e}")


def ibtn(target, label, icon, **kw):
    """Button with a Material icon; falls back to a plain button on older Streamlit."""
    try:
        return target.button(label, icon=icon, **kw)
    except TypeError:
        return target.button(label, **kw)


def toggle_menu():
    st.session_state.menu_open = not st.session_state.menu_open


def header():
    files = find_audio_files()
    playing = bool(files) and bool(st.session_state.get("music_on", False))
    with st.container(key="nav"):
        cols = st.columns([4.2, 1.35, 1.2, 1.3], vertical_alignment="center")
        with cols[0].container(key="brandc"):  # the logo is a button: click it to go Home
            st.button("SEEDHE MAUT MEMORY", key="brand_btn", help="Back to Home", on_click=go, args=("Home",))
        with cols[1].container(key="mus_on" if playing else "mus_off"):
            try:
                pop = st.popover("Music", icon=":material/music_note:")
            except TypeError:
                pop = st.popover("Music")
            except AttributeError:  # very old Streamlit
                pop = st.expander("Music")
            with pop:
                music_controls(files)
        dark = st.session_state.theme == "dark"
        with cols[2].container(key="themec"):
            ibtn(st, "Light" if dark else "Dark", ":material/light_mode:" if dark else ":material/dark_mode:",
                 key="theme_btn", on_click=toggle_theme)
        with cols[3].container(key="menuc"):
            opened = st.session_state.menu_open
            ibtn(st, "Close" if opened else "Menu", ":material/close:" if opened else ":material/menu:",
                 key="menu_btn", on_click=toggle_menu)
    music_host(files)


def render_menu(df):
    """Full-width menu view with giant type, opened by the Menu button."""
    st.markdown(section_head("Menu", "Where to?"), unsafe_allow_html=True)
    with st.container(key="menuview"):
        for i, p in enumerate(PAGES):
            st.button(p, key=f"menu_{i}", type="primary" if st.session_state.page == p else "secondary",
                      on_click=go, args=(p,))
    st.markdown(f'<p class="note">{df["title"].nunique()} songs, {len(df)} passages. Runs locally: bge-m3 embeddings and '
                'Llama 3.2 3B through Ollama.</p>', unsafe_allow_html=True)


def site_footer():
    st.markdown('<div class="foot"><span>&copy; 2026 Seedhe Maut Memory</span>'
                '<span>A fan-built RAG project. Not affiliated with Seedhe Maut or their labels.</span></div>', unsafe_allow_html=True)


# =============================================================================
# Pages
# =============================================================================
def waveform_html(df, cmap, n=90):
    """One bar per sampled passage. Height follows passage length, colour follows the song."""
    lens = df["text"].astype(str).str.len().to_numpy(dtype=float)
    if len(lens) == 0:
        return ""
    idx = np.linspace(0, len(lens) - 1, min(n, len(lens))).astype(int)
    sel = lens[idx]
    span = sel.max() - sel.min()
    norm = (sel - sel.min()) / span if span else np.full_like(sel, 0.5)
    rows = df.iloc[idx].itertuples()
    return "".join(f'<i title="{html.escape(str(r.title))} {r.start_timestamp}" '
                   f'style="--h:{12 + int(v * 88)}%;--d:{k * 14}ms;--c:{cmap.get(r.title, "#ece8df")}"></i>'
                   for k, (r, v) in enumerate(zip(rows, norm)))


def section_head(title, note=""):
    return f'<div class="sec"><b>{html.escape(title)}</b><span>{html.escape(note)}</span></div>'


def song_tiles_html(df, cmap):
    """One tile per song. The bars are that song's real passages (height = passage length)."""
    out = []
    for i, t in enumerate(sorted(df["title"].unique())):
        sub = df[df["title"] == t].sort_values("start")
        lens = sub["text"].astype(str).str.len().to_numpy(dtype=float)
        sel = lens[np.linspace(0, len(lens) - 1, min(24, len(lens))).astype(int)]
        span = sel.max() - sel.min()
        norm = (sel - sel.min()) / span if span else np.full_like(sel, 0.5)
        bars = "".join(f'<i style="--h:{18 + int(v * 82)}%"></i>' for v in norm)
        out.append(f'<div class="tile" style="--c:{cmap[t]};--i:{i}"><span class="no">{i + 1:02d}</span>'
                   f'<div><div class="bars">{bars}</div><div class="tt">{html.escape(t)}</div>'
                   f'<div class="meta">{len(sub)} passages, up to {seconds_to_timestamp(sub["end"].max())}</div></div></div>')
    return '<div class="tiles">' + "".join(out) + "</div>"


def page_home(df):
    cmap = color_map()
    photo = image_assets()["photo"]
    titles = sorted(df["title"].unique())
    st.markdown('<div class="hero"><div class="h-display" role="heading" aria-level="1">'
                '<span class="ln"><span>THE SOUND</span></span>'
                '<span class="ln"><span>HAS A MEMORY<b class="dot">.</b></span></span></div></div>', unsafe_allow_html=True)
    left, right = st.columns([5, 7], gap="large")
    with left:
        if photo:
            st.markdown(f'<div class="photo"><img src="{photo}" alt="Encore ABJ and Calm of Seedhe Maut">'
                        '<span class="cap">Encore ABJ x Calm</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="photo-ph"><span style="color:#ff3b2f">ENCORE ABJ</span><span style="color:#ffb703">CALM</span>'
                        '<small>Save your duo photo as seedhe_maut.jpg in the project folder and it shows up here.</small></div>',
                        unsafe_allow_html=True)
    with right:
        st.markdown("<p class=\"lede\">Explore the bars, decode the references, and find every timestamp hidden inside Seedhe Maut's music.</p>"
                    f'<p class="facts"><b>{len(titles)}</b> songs in the archive, <b>{len(df)}</b> timestamped passages.</p>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        ibtn(c1, "Ask the archive", PAGE_ICON["Ask AI"], key="home_ask", type="primary", on_click=go, args=("Ask AI",))
        ibtn(c2, "Explore timestamps", PAGE_ICON["Timestamp Explorer"], key="home_ts", on_click=go, args=("Timestamp Explorer",))
        c3, c4 = st.columns(2)
        ibtn(c3, "Break down a bar", PAGE_ICON["Bar Breakdown"], key="home_bb", on_click=go, args=("Bar Breakdown",))
        ibtn(c4, "About the duo", PAGE_ICON["About"], key="home_about", on_click=go, args=("About",))
    st.markdown(f'<div class="wave" aria-hidden="true">{waveform_html(df, cmap)}</div>', unsafe_allow_html=True)
    st.markdown('<div class="marquee"><div class="track">'
                + "".join(f'<span style="--c:{cmap[t]}">{html.escape(t)}</span>' for t in titles) * 2
                + "</div></div>", unsafe_allow_html=True)
    st.markdown(section_head("The archive", f"{len(titles)} songs"), unsafe_allow_html=True)
    with st.container(key="chips"):
        sel = st.radio("Filter by song", ["All songs"] + titles, horizontal=True, key="arch_sel", label_visibility="collapsed")
    if sel == "All songs":
        st.markdown(song_tiles_html(df, cmap), unsafe_allow_html=True)
        st.markdown('<p class="note">Each bar is a passage from the song, sized by its length. Pick a song above to read its passages with timestamps.</p>',
                    unsafe_allow_html=True)
    else:
        sub = df[df["title"] == sel].sort_values("start")
        st.markdown(cards_html(sub[COLS].to_dict("records")), unsafe_allow_html=True)
    st.markdown('<p class="note">Lyrics are an English translation of the Hindi audio produced by Whisper, so wording can '
                'differ from the original verses.</p>', unsafe_allow_html=True)


ABOUT_MEMBERS = [
    {"name": "Calm", "real": "Siddhant Sharma", "meta": "From Nainital, Uttarakhand. Based in Delhi.", "c": "#3b9cff",
     "note": "Rapper and producer. He used to rap in English and switched to Hindi when the duo worked with Prabh Deep on Class-Sikh Maut, Vol. II."},
    {"name": "Encore ABJ", "real": "Abhijay Negi", "meta": "From Pauri Garhwal, Uttarakhand. Based in Delhi.", "c": "#ff3b2f",
     "note": "Rapper. He helped run the Spit Dope battle league in Delhi, which is where the two met."},
]
ABOUT_STORY = [
    "Seedhe Maut is a hip-hop duo from Delhi. Both members were born in Uttarakhand and made their name in the capital's rap scene.",
    "They met at Spit Dope Inc., an underground battle-rap league in Hauz Khas Village, Delhi. Calm went up for a freestyle and caught Encore ABJ's attention. After battles and cyphers together they started recording, and the duo took shape around 2015 or 2016 (sources give different years).",
    "The name means straight death in Hindi. It comes from a slang phrase Calm's brother used with his friends for giving something your full potential.",
    "Their sound is dense, hard-hitting Hindi rap with references from video games, anime and pop culture, alongside songs about society, politics, romance and the education system.",
]
ABOUT_TIMELINE = [
    ("2015-16", "Calm and Encore ABJ meet at Spit Dope Inc. in Hauz Khas Village and begin recording together."),
    ("2017", "Their first song as a duo, Seedhe Maut Anthem, and the mixtape 2 Ka Pahada (20 May), produced by Sez on the Beat. They sign to Azadi Records."),
    ("2018", "Shaktimaan leads into the debut album Bayaan, released on 28 December."),
    ("2019", "Chalo Chalein with Ritviz for the Bacardi Sessions."),
    ("2021", "The mixtape न (8 September), with Nanchaku featuring MC Stan. They are picked for YouTube's Foundry class and host Red Bull Spotlight."),
    ("2022", "Nayaab (27 May), two years in the making. Anaadi wins Best Music Video at the 7th Radio City Freedom Awards."),
    ("2023", "Lunch Break (19 August), a mixtape packed with guests. Mint names it one of the ten best albums of the year."),
    ("2024", "The Lunch Break tour in March. They leave Azadi Records and go independent with their own label, DL91 Era, then release the EPs Shakti (15 August) and Kshama (14 December), inspired by a poem by Ramdhari Singh Dinkar."),
    ("2025", "DL91 FM (15 May), a label compilation produced by Hurricane. A set at Glastonbury in June, then the 15-city SMX India Tour from November to mark ten years."),
    ("2026", "The SMX Global Tour is announced: ten countries, April to June."),
]
ABOUT_WINS = [
    ("Their own label", "After leaving Azadi Records they launched DL91 Era, the independent label behind Shakti, Kshama and DL91 FM."),
    ("Best Music Video", "Anaadi, from Nayaab, won Best Music Video at the 7th Radio City Freedom Awards."),
    ("Glastonbury", "Played a set at Glastonbury Festival in June 2025."),
    ("YouTube Foundry", "Picked for YouTube's 2021 Foundry class and performed at YouTube Fanfest India in 2022 and 2024."),
    ("Year-end lists", "Lunch Break made Mint's ten best albums of 2023, and Lifted Asia named them among its best emerging artists of 2022."),
    ("Ten years, two tours", "A 15-city SMX India Tour for their tenth anniversary, then the SMX Global Tour across ten countries in 2026."),
    ("Big collaborations", "Worked with Ritviz, MC Stan, KR$NA, Badshah and Foreign Beggars, and joined Maithili Thakur and Ravi Kishan on Coke Studio Bharat's Holi Re Rasiya."),
    ("Screen and games", "Guest judges on India's Got Latent and MTV Hustle, hosts of Red Bull Spotlight in 2021, and Raat Ki Rani was reported to feature in a Call of Duty mission."),
]


def page_about(df):
    heading("About Seedhe Maut", "Who they are, where they come from and how it started.")
    for col, m in zip(st.columns(2, gap="large"), ABOUT_MEMBERS):
        col.markdown(f'<div class="card member" style="--c:{m["c"]}"><div class="song">{html.escape(m["name"])}</div>'
                     f'<p class="meta">{html.escape(m["real"])}<br>{html.escape(m["meta"])}</p>'
                     f'<p class="sub">{html.escape(m["note"])}</p></div>', unsafe_allow_html=True)
    st.markdown('<p class="kicker">How it started</p><div class="story">'
                + "".join(f"<p>{html.escape(t)}</p>" for t in ABOUT_STORY) + "</div>", unsafe_allow_html=True)
    st.markdown('<p class="kicker">Timeline</p><div class="tl">'
                + "".join(f'<div class="tl-item" style="--c:{PALETTE[i % len(PALETTE)]}"><div class="tl-year">{y}</div>'
                          f'<p>{html.escape(t)}</p></div>' for i, (y, t) in enumerate(ABOUT_TIMELINE)) + "</div>",
                unsafe_allow_html=True)
    st.markdown('<p class="kicker">Milestones</p><div class="grid">'
                + "".join(f'<div class="card" style="--c:{PALETTE[(i + 2) % len(PALETTE)]}"><div class="song">{html.escape(t)}</div>'
                          f'<p class="sub">{html.escape(b)}</p></div>' for i, (t, b) in enumerate(ABOUT_WINS)) + "</div>",
                unsafe_allow_html=True)
    st.markdown(f'<p class="kicker">In this archive</p><p class="sub">This project indexes {df["title"].nunique()} Seedhe Maut songs '
                'from the audio you processed. Ask a question and the answer is built from those lyrics.</p>', unsafe_allow_html=True)
    ibtn(st, "Ask the archive", PAGE_ICON["Ask AI"], key="about_ask", on_click=go, args=("Ask AI",))
    st.caption("Compiled from public sources and last checked in November 2026: "
               "[Wikipedia](https://en.wikipedia.org/wiki/Seedhe_Maut), "
               "[Apple Music](https://music.apple.com/au/artist/seedhe-maut/1233336608) and "
               "[Rolling Stone India](https://rollingstoneindia.com/seedhe-maut-announce-smx-world-tour). "
               "Dates and details can change, so check them for the latest.")


def render_message(m):
    with st.chat_message(m["role"]):
        if m.get("error"):
            st.error(m["content"])
            return
        st.markdown(m["content"])
        if m.get("sources"):
            st.markdown('<p class="kicker">Retrieved passages</p>' + cards_html(m["sources"], score=True),
                        unsafe_allow_html=True)


def ask_later(question):
    st.session_state.pending = question


def page_ask(df):
    heading("Ask the archive", "Questions are matched against the lyric passages first. The answer is written only from what comes back.")
    prompt = st.chat_input("Ask about a topic, a word or a song")
    if st.session_state.pending:
        prompt, st.session_state.pending = st.session_state.pending, None
    chat = st.session_state.chat
    if chat:
        st.button("Clear conversation", key="clear_chat", on_click=lambda: st.session_state.update(chat=[]))
    elif not prompt:
        for col, q in zip(st.columns(2) * 2, SUGGESTIONS):
            col.button(q, key=f"sug_{q}", on_click=ask_later, args=(q,))
    for m in chat:
        render_message(m)
    if not prompt:
        return
    user_msg = {"role": "user", "content": prompt}
    render_message(user_msg)
    loader = show_loader("Searching the lyrics")
    try:
        answer, sources = ask_ai(prompt)
        reply = {"role": "assistant", "content": answer, "sources": sources.to_dict("records")}
    except BackendError as e:
        reply = {"role": "assistant", "content": str(e), "error": True}
    except Exception as e:
        reply = {"role": "assistant", "content": f"Something went wrong: {e}", "error": True}
    loader.empty()
    render_message(reply)
    chat.extend([user_msg, reply])


def page_timestamps(df):
    heading("Timestamp Explorer", "Find where a word, a phrase or an idea shows up, down to the second.")
    with st.form("ts_form", border=False):
        query = st.text_input("Search lyrics", placeholder="a word, a phrase or an idea", key="ts_q")
        mode = st.radio("Search type", ["Keyword", "Semantic"], horizontal=True, key="ts_mode")
        submitted = st.form_submit_button("Explore timestamps", type="primary")
    st.markdown('<p class="note">Keyword matches the words as written. Semantic matches the meaning, so it also finds '
                'lines that never use your exact word.</p>', unsafe_allow_html=True)
    if submitted:
        if not query.strip():
            st.warning("Type a word, a phrase or an idea first.")
        else:
            loader = show_loader("Scanning every passage")
            try:
                res = find_timestamp_matches(query, mode=mode, top_k=20)
                st.session_state.ts_result = {"query": query.strip(), "mode": mode, "records": res.to_dict("records")}
            except BackendError as e:
                st.session_state.ts_result = None
                st.error(str(e))
            except Exception as e:
                st.session_state.ts_result = None
                st.error(f"Something went wrong: {e}")
            loader.empty()
    r = st.session_state.ts_result
    if not r:
        return
    if not r["records"]:
        st.info("No matching lyrics found. Try fewer words, or switch to Semantic search.")
        return
    st.markdown(f'<p class="kicker">{len(r["records"])} passages for "{html.escape(r["query"])}" ({r["mode"].lower()} search)</p>',
                unsafe_allow_html=True)
    for i, rec in enumerate(r["records"]):
        st.markdown(cards_html([rec], query=r["query"] if r["mode"] == "Keyword" else None, score=r["mode"] == "Semantic"),
                    unsafe_allow_html=True)
        st.button("Break this bar down", key=f"to_bb_{i}", on_click=send_to_breakdown, args=(rec["chunk_id"], rec["text"]))


def use_passage(chunk_id):
    df, _ = load_data()
    row = df[df["chunk_id"] == chunk_id].iloc[0]
    send_to_breakdown(chunk_id, str(row["text"]).strip())
    st.session_state.page = "Bar Breakdown"


def page_breakdown(df):
    heading("Bar Breakdown", "Meaning, wordplay and references for a bar, grounded in the retrieved lyrics.")
    with st.expander("Pick a passage from the dataset"):
        song = st.selectbox("Song", sorted(df["title"].unique()), key="bb_song")
        sub = df[df["title"] == song].sort_values("start")
        labels = {int(r.chunk_id): f"{r.start_timestamp}  {str(r.text).strip()[:70]}" for r in sub.itertuples()}
        cid = st.selectbox("Passage", list(labels), format_func=labels.get, key="bb_passage")
        st.button("Use this passage", key="bb_use", on_click=use_passage, args=(cid,))
    question = st.text_input("What do you want to understand?", key="bb_q", placeholder="What does this bar mean?")
    lyric = st.text_area("Selected lyric (optional)", key="bb_lyric", height=110)
    if st.button("Break down the bars", type="primary", key="bb_go"):
        if not (question.strip() or lyric.strip()):
            st.warning("Enter a question, a lyric, or both.")
        else:
            anchor = st.session_state.bb_anchor
            anchor_id = anchor["chunk_id"] if anchor and anchor["text"].strip() == lyric.strip() else None
            loader = show_loader("Breaking down the bars")
            try:
                answer, sources = bar_breakdown_ai(question or "Explain this lyric.", lyric or None, anchor_id)
                st.session_state.bb_result = {"answer": answer, "sources": sources.to_dict("records"),
                                              "anchor": anchor_id, "lyric": lyric.strip()}
            except BackendError as e:
                st.session_state.bb_result = None
                st.error(str(e))
            except Exception as e:
                st.session_state.bb_result = None
                st.error(f"Something went wrong: {e}")
            loader.empty()
    r = st.session_state.bb_result
    if not r:
        return
    srcs = r["sources"]
    picked = [s for s in srcs if r["anchor"] is not None and int(s["chunk_id"]) == r["anchor"]]
    rest = [s for s in srcs if s not in picked]
    if picked:
        st.markdown('<p class="kicker">Original lyric</p>' + cards_html(picked), unsafe_allow_html=True)
    elif r["lyric"]:
        st.markdown('<p class="kicker">Your lyric</p><div class="card"><p class="lyric">'
                    f'{html.escape(r["lyric"])}</p><p class="sub">Not matched to a specific song or timestamp.</p></div>',
                    unsafe_allow_html=True)
    st.markdown('<p class="kicker">Interpretation</p>', unsafe_allow_html=True)
    with st.container(key="answer"):
        st.markdown(r["answer"])
    if rest:
        st.markdown('<p class="kicker">Retrieved context</p>' + cards_html(rest, score=True), unsafe_allow_html=True)


# =============================================================================
# App
# =============================================================================
for k, v in {"page": "Home", "theme": "dark", "chat": [], "pending": None, "ts_result": None,
             "bb_result": None, "bb_anchor": None, "bb_lyric": "", "bb_q": "", "menu_open": False}.items():
    st.session_state.setdefault(k, v)

inject_css()
header()
try:
    data_df, _ = load_data()
except BackendError as e:
    st.error(str(e))
    st.stop()

if st.session_state.menu_open:
    render_menu(data_df)
else:
    {"Home": page_home, "Ask AI": page_ask, "Timestamp Explorer": page_timestamps,
     "Bar Breakdown": page_breakdown, "About": page_about}[st.session_state.page](data_df)
site_footer()
