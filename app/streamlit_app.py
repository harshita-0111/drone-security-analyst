"""Drone Security Analyst - dashboard.   Run: streamlit run app/streamlit_app.py"""
import json
import re
import sys
import tempfile
from datetime import time as dtime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.incidents import build_incidents  # noqa: E402
from agent.index import FrameIndex  # noqa: E402
from agent.models import SEVERITY_ORDER, Frame, Telemetry, to_sec  # noqa: E402
from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.qa import answer, summarize  # noqa: E402

def _ver(v):
    return tuple(int("".join(c for c in x if c.isdigit()) or 0) for x in v.split(".")[:2])


STRETCH = {"width": "stretch"} if _ver(st.__version__) >= (1, 49) else {"use_container_width": True}

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

SITE = json.loads((ROOT / "config" / "site.json").read_text())
ZONES = SITE["zones"]
CLIPS = json.loads((ROOT / "config" / "clips.json").read_text())["clips"]
SEV_COLOR = {"CRITICAL": "#c8102e", "HIGH": "#e8590c", "MEDIUM": "#d99a00", "LOW": "#2f9e44", "INFO": "#868e96"}
SEV_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {font-family:'Inter',system-ui,sans-serif !important;}
.block-container{padding-top:1.4rem;max-width:1180px}
.hero{background:linear-gradient(135deg,#0b1f3a 0%,#1d4ed8 70%,#3b82f6 100%);color:#fff;border-radius:20px;padding:30px 34px;margin-bottom:22px;box-shadow:0 10px 30px rgba(29,78,216,.18)}
.hero .kicker{font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;opacity:.8;font-weight:600}
.hero .title{font-size:2.1rem;font-weight:800;margin:6px 0 8px;line-height:1.15}
.hero .sub{font-size:1.02rem;opacity:.92;max-width:760px;line-height:1.5}
.pill{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.18);border-radius:999px;padding:4px 12px;font-size:.78rem;margin:14px 6px 0 0}
.step{background:#fff;border:1px solid #e7eaf0;border-radius:16px;padding:18px 18px 16px;height:100%;box-shadow:0 1px 3px rgba(16,24,40,.04)}
.step .n{display:inline-flex;width:28px;height:28px;border-radius:50%;background:#e8efff;color:#1d4ed8;align-items:center;justify-content:center;font-weight:800;font-size:.85rem;margin-right:10px}
.step .h{font-weight:700;font-size:1rem}
.step p{margin:10px 0 0;color:#4b5563;font-size:.9rem;line-height:1.5}
.section{font-size:1.3rem;font-weight:800;margin:26px 0 4px;color:#111827}
.hint{color:#6b7280;font-size:.9rem;margin-bottom:12px}
.card{background:#fff;border:1px solid #e7eaf0;border-left:5px solid var(--c);border-radius:12px;padding:12px 15px;margin-bottom:10px;box-shadow:0 1px 2px rgba(16,24,40,.04)}
.sev{display:inline-block;padding:2px 9px;border-radius:999px;color:#fff;font-size:.72rem;font-weight:700;letter-spacing:.03em}
.card .meta{color:#6b7280;font-size:.8rem}
.card .msg{margin-top:6px;font-weight:600;color:#111827}
.card .rec{margin-top:4px;color:#374151;font-size:.88rem}
.kpi{background:#fff;border:1px solid #e7eaf0;border-radius:14px;padding:14px 16px;text-align:left}
.kpi .v{font-size:1.6rem;font-weight:800;color:#111827}
.kpi .l{font-size:.8rem;color:#6b7280;margin-top:2px}
.quiet{background:#ecfdf3;border:1px solid #bbf7d0;color:#166534;border-radius:12px;padding:14px 16px;font-weight:500}
.logrow{font-size:.9rem;padding:4px 0;border-bottom:1px dashed #eceff4}
.inc-h{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.inc-t{font-size:1.08rem;font-weight:700;color:#111827;margin:8px 0 2px}
.inc-who{color:#4b5563;font-size:.88rem}
.risk{display:inline-block;border-radius:8px;padding:2px 8px;font-weight:700;font-size:.8rem;background:#f1f5f9;color:#0f172a;border:1px solid #e2e8f0}
.tl{border-left:2px solid #e5e7eb;margin-left:4px;padding-left:12px}
.tl div{font-size:.86rem;padding:3px 0;color:#374151}
.tl .al{font-weight:700}
.evid{background:#f8fafc;border:1px dashed #cbd5e1;border-radius:10px;padding:14px;color:#475569;font-size:.88rem}
.linked{background:#eef2ff;color:#3730a3;border-radius:8px;padding:6px 10px;font-size:.84rem;margin-top:6px;display:inline-block}
.foot{color:#9ca3af;font-size:.8rem;text-align:center;margin:34px 0 10px}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading the demo day…")
def demo_index():
    db = ROOT / "data" / "demo.db"
    if not db.exists():
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_demo import build
        build(str(db))
    return FrameIndex(str(db))


def play(path):
    try:
        st.video(str(path), autoplay=True, muted=True, loop=True)
    except TypeError:
        st.video(str(path))


def kpi(col, value, label):
    col.markdown(f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{label}</div></div>",
                 unsafe_allow_html=True)


def alert_card(a):
    c = SEV_COLOR.get(a["severity"], "#888")
    st.markdown(
        f"<div class='card' style='--c:{c}'><span class='sev' style='background:{c}'>{a['severity']}</span>"
        f" &nbsp;<span class='meta'><b>{a['ts'][:5]}</b> · {a['category']}</span>"
        f"<div class='msg'>{a['message']}</div><div class='rec'>➜ {a['recommendation']}</div></div>",
        unsafe_allow_html=True)



def _img(p):
    if not p:
        return None
    q = Path(p)
    q = q if q.is_absolute() else ROOT / q
    return q if q.exists() else None


def incident_card(inc):
    c = SEV_COLOR.get(inc["severity"], "#888")
    rng = inc["start"][:5] + ("" if inc["start"][:5] == inc["end"][:5] else f"–{inc['end'][:5]}")
    with st.container(border=True):
        st.markdown(
            f"<div class='inc-h'><span class='sev' style='background:{c}'>{inc['severity']}</span>"
            f"<b>Incident #{inc['id']}</b><span class='meta'>{rng} · {', '.join(inc['categories'])}</span>"
            f"<span class='risk'>risk {inc['risk']}/100</span></div>"
            f"<div class='inc-t'>{inc['title']}</div>"
            f"<div class='inc-who'>Involves: {', '.join(inc['who']) or 'the scene / the drone'} · "
            f"{len(inc['alerts'])} alert(s) grouped</div>"
            + "".join(f"<div class='linked'>🔗 Same object as incident #{l}, earlier today</div>" for l in inc["linked"]),
            unsafe_allow_html=True)
        l, r = st.columns([2, 3], gap="medium")
        with l:
            img = _img(inc.get("snapshot"))
            if img:
                st.image(str(img), caption="Evidence: clearest view from the drone")
            else:
                cap = re.sub(r"\s*#\S+", "", inc["evidence_caption"])
                st.markdown(f"<div class='evid'>📷 <b>Drone saw</b><br>“{cap}”</div>", unsafe_allow_html=True)
        with r:
            rows = []
            for t in inc["timeline"][-8:]:
                if t["kind"] == "alert":
                    cc = SEV_COLOR.get(t["severity"], "#888")
                    rows.append(f"<div class='al' style='color:{cc}'>{t['ts'][:5]} · ⚠ {t['text']}</div>")
                else:
                    rows.append(f"<div>{t['ts'][:5]} · {t['text']}</div>")
            st.markdown("**What happened**<div class='tl'>" + "".join(rows) + "</div>", unsafe_allow_html=True)
        st.markdown("**Recommended action**\n" + "\n".join(f"{i + 1}. {a}" for i, a in enumerate(inc["actions"])))
        with st.expander(f"Why risk {inc['risk']}?"):
            for why, pts in inc["lead"]["factors"]:
                st.markdown(f"`{'+' if pts >= 0 else ''}{pts}` &nbsp; {why}", unsafe_allow_html=True)
            st.caption("Severity comes from the rule that fired; risk ranks incidents using context: zone, time, "
                       "behaviour, history, and whether the object is known or expected.")


def keep(alerts, cats, min_sev):
    floor = SEVERITY_ORDER[min_sev]
    return [a for a in alerts if a["category"] in cats and SEVERITY_ORDER.get(a["severity"], 0) >= floor]


def peak_parked(ix, lo=0, hi=86400):
    best = 0
    for f in ix._rows("SELECT caption, ts_sec FROM frames WHERE source='video'"):
        if lo <= f["ts_sec"] <= hi:
            m = re.search(r"occupancy (\d+) parked", f["caption"])
            best = max(best, int(m.group(1))) if m else best
    return best


# ------------------------------------------------------------------ header + guide
st.markdown("""
<div class='hero'>
  <div class='kicker'>FlytBase · Agentic AI prototype</div>
  <div class='title'>Drone Security Analyst</div>
  <div class='sub'>A docked drone watches a property. This agent reads its video and telemetry, remembers who came
  and went, raises alerts when something needs attention, and answers your questions about what it saw.</div>
  <span class='pill'>YOLO11 + ByteTrack</span><span class='pill'>Entity memory</span>
  <span class='pill'>Rules engine</span><span class='pill'>SQLite frame index</span><span class='pill'>Q&amp;A</span>
</div>""", unsafe_allow_html=True)

st.markdown("<div class='section'>How to use this dashboard</div>", unsafe_allow_html=True)
g1, g2, g3 = st.columns(3, gap="medium")
g1.markdown("<div class='step'><span class='n'>1</span><span class='h'>Pick your footage</span>"
            "<p>Start with the preloaded demo, or upload your own drone clip. We analyse the first 30 seconds.</p></div>",
            unsafe_allow_html=True)
g2.markdown("<div class='step'><span class='n'>2</span><span class='h'>Give the agent context</span>"
            "<p>Tell it when the clip was recorded and where on the property. Choose what to watch for (security, "
            "safety) and how serious an alert must be before it reaches you.</p></div>", unsafe_allow_html=True)
g3.markdown("<div class='step'><span class='n'>3</span><span class='h'>Review and ask</span>"
            "<p>Watch the agent's view with boxes and alert banners, then open <b>Explore</b> to browse alerts, search "
            "frames by time or object, or ask questions in plain English.</p></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ step 1: source
st.markdown("<div class='section'>1 · Choose footage</div>", unsafe_allow_html=True)
source = st.radio("Footage", ["Demo: one day at the property", "Analyse my own clip"],
                  horizontal=True, label_visibility="collapsed")
is_demo = source.startswith("Demo")

ix, video, flagged_window, clip_label = None, None, (0, 86400), ""

if is_demo:
    st.markdown("<div class='hint'>A scripted 24-hour day at a warehouse property, plus two real drone clips placed "
                "on the same timeline. Nothing to upload: just set your filters below.</div>", unsafe_allow_html=True)
    ix = demo_index()
    hero = next((c for c in CLIPS if c["name"] == "emergency"), CLIPS[0] if CLIPS else None)
    if hero:
        ann = ROOT / "data" / "annotated" / f"{hero['name']}.mp4"
        video = ann if ann.exists() else ROOT / hero["video"]
        s0 = to_sec(hero["start_ts"])
        flagged_window = (s0, s0 + 3600)
        clip_label = f"Real drone clip, placed at {hero['start_ts'][:5]} on the demo day"
    st.markdown("<div class='section'>2 · What should the agent report?</div>", unsafe_allow_html=True)
    f1, f2 = st.columns(2, gap="large")
    cats = f1.multiselect("Watch for", ["security", "safety"], default=["security", "safety"],
                          format_func=str.title)
    min_sev = f2.select_slider("Only show alerts that are at least", SEV_LEVELS, value="MEDIUM")
else:
    with st.container(border=True):
        up = st.file_uploader("Drop a drone clip here (mp4, mov, avi)", type=["mp4", "mov", "m4v", "avi"])
        st.markdown("<div class='section' style='margin-top:6px'>2 · Context and what to report</div>",
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        rec = c1.time_input("When was it recorded?", value=dtime(23, 30), step=300,
                            help="Night (22:00 to 05:00) switches on rules like loitering and after-hours vehicles.")
        zone = c2.selectbox("Where on the property?", list(ZONES), index=list(ZONES).index("parking"),
                            format_func=lambda z: ZONES[z]["name"].title())
        c3, c4 = st.columns(2, gap="large")
        cats = c3.multiselect("Watch for", ["security", "safety"], default=["security", "safety"],
                              format_func=str.title)
        min_sev = c4.select_slider("Only show alerts that are at least", SEV_LEVELS, value="MEDIUM")
        with st.expander("Advanced"):
            scale = st.slider("Clock speed-up", 1, 20, 6,
                              help="Short clips cover only seconds. Speeding the clock lets a 30 s clip stand in for "
                                   "a few minutes of watching, so dwell-time rules such as loitering can fire.")
        go = st.button("Analyse clip", type="primary", disabled=up is None or not cats)

    if go and up is not None:
        work = Path(tempfile.mkdtemp(prefix="drone_"))
        src = work / ("upload" + Path(up.name).suffix.lower())
        src.write_bytes(up.getbuffer())
        bar = st.progress(0.0, text="Starting…")
        try:
            from agent.uploaded import analyse_clip
            res = analyse_clip(str(src), str(work), rec.strftime("%H:%M:00"), zone, cats, scale,
                               progress=lambda p, m: bar.progress(min(max(p, 0.0), 1.0), text=m))
            res["name"] = up.name
            res["start"] = rec.strftime("%H:%M")
            st.session_state["upload"] = res
            st.session_state.pop("upload_ix", None)
        except ImportError:
            st.error("Video analysis needs the `ultralytics` package on this server.")
        except Exception as ex:
            st.error(f"Could not analyse this clip: {ex}")
        finally:
            bar.empty()

    res = st.session_state.get("upload")
    if res:
        if "upload_ix" not in st.session_state:
            st.session_state["upload_ix"] = FrameIndex(res["db"])
        ix = st.session_state["upload_ix"]
        video = Path(res["video"])
        s0 = to_sec(res["start"])
        flagged_window = (s0, s0 + 86400)
        clip_label = f"{res['name']} · recorded {res['start']} · {res['detections']} detections"
    else:
        st.info("Upload a clip and press **Analyse clip**. Analysis takes 1 to 2 minutes on this server.", icon="⬆️")

if ix is None:
    st.stop()
if not cats:
    st.warning("Pick at least one thing to watch for.")
    st.stop()

alerts_all = ix.alerts()
alerts = keep(alerts_all, cats, min_sev)
ents = ix.entities()

# ------------------------------------------------------------------ step 3: results
st.markdown("<div class='section'>3 · What the agent saw</div>", unsafe_allow_html=True)
st.markdown(f"<div class='hint'>{clip_label}</div>", unsafe_allow_html=True)
left, right = st.columns([3, 2], gap="large")
with left:
    if video and Path(video).exists():
        play(video)
        st.caption("🔵 person · 🟠 moving vehicle · ⚪ parked vehicle. The top bar shows live counts; a coloured banner "
                   "appears at the bottom whenever a rule fires.")
    else:
        st.warning("Video not available in this deployment.")
with right:
    lo, hi = flagged_window
    in_clip = [a for a in alerts if lo <= a["ts_sec"] <= hi] if is_demo else alerts
    st.markdown("**Flagged in this clip**")
    clip_incs = build_incidents(ix, in_clip)
    if clip_incs:
        for inc in clip_incs:
            c = SEV_COLOR.get(inc["severity"], "#888")
            st.markdown(f"<div class='card' style='--c:{c}'><span class='sev' style='background:{c}'>{inc['severity']}</span>"
                        f" &nbsp;<span class='meta'><b>{inc['start'][:5]}</b> · risk {inc['risk']}/100</span>"
                        f"<div class='msg'>{inc['title']}</div><div class='rec'>➜ {inc['actions'][0] if inc['actions'] else ''}</div></div>",
                        unsafe_allow_html=True)
        st.caption("Full incident cards with evidence and timeline are in Explore → Incidents.")
    else:
        st.markdown("<div class='quiet'>✓ Nothing at or above your threshold. Quiet clip.</div>",
                    unsafe_allow_html=True)
    clip_ents = [e for e in ents if e["first_seen"] and lo <= to_sec(e["first_seen"]) <= hi] if is_demo else ents
    k1, k2, k3 = st.columns(3)
    kpi(k1, sum(e["cls"] == "person" for e in clip_ents), "people tracked")
    kpi(k2, sum(e["cls"] == "vehicle" for e in clip_ents), "moving vehicles")
    kpi(k3, peak_parked(ix, lo, hi), "peak parked")

st.info("**Summary:** " + summarize(ix), icon="📝")

# ------------------------------------------------------------------ explore
st.markdown("<div class='section'>Explore</div>", unsafe_allow_html=True)
st.markdown("<div class='hint'>Everything below uses " + ("the demo day" if is_demo else "your clip") +
            " and the filters you chose.</div>", unsafe_allow_html=True)
names = ["🚨 Incidents", "💬 Ask the agent", "🔎 Search frames", "📋 Event log", "🧪 Try it live"]
if is_demo:
    names.insert(3, "🎥 Other clip")
tabs = dict(zip(names, st.tabs(names)))

with tabs["🚨 Incidents"]:
    incs = build_incidents(ix, alerts)
    incs.sort(key=lambda i: (-SEVERITY_ORDER.get(i["severity"], 0), -i["risk"], i["start_sec"]))
    st.markdown(f"<div class='hint'><b>{len(alerts)} alerts</b> grouped into <b>{len(incs)} incidents</b>, "
                "most urgent first. Related alerts about the same object or moment are merged so you read one "
                "story instead of many pings.</div>", unsafe_allow_html=True)
    if not incs:
        st.markdown("<div class='quiet'>No incidents match your filters.</div>", unsafe_allow_html=True)
    for inc in incs:
        incident_card(inc)
    with st.expander("Show raw alerts and timeline"):
        a_l, a_r = st.columns([3, 2], gap="large")
        with a_l:
            for a in alerts:
                alert_card(a)
        with a_r:
            if alerts:
                import altair as alt
                df = pd.DataFrame(alerts).drop(columns=["factors"])
                df["hour"] = df["ts_sec"] / 3600
                ch = alt.Chart(df).mark_circle(size=200, opacity=.9).encode(
                    x=alt.X("hour:Q", scale=alt.Scale(domain=[0, 24]), title="hour of day"),
                    y=alt.Y("severity:N", sort=SEV_LEVELS[::-1], title=None),
                    color=alt.Color("severity:N", scale=alt.Scale(domain=list(SEV_COLOR), range=list(SEV_COLOR.values())),
                                    legend=None),
                    tooltip=["ts", "severity", "risk", "message"]).properties(height=220)
                st.altair_chart(ch, **STRETCH)

with tabs["💬 Ask the agent"]:
    st.markdown("Ask in plain English. Try one of these:")
    sugg = ["What objects were in the video?", "Any alerts at night?", "Show all truck events",
            "How many people were there?", "Give me a summary", "What happened between 18:00 and 19:00?"]
    cols = st.columns(3)
    for i, s in enumerate(sugg):
        if cols[i % 3].button(s, key=f"s{i}", **STRETCH):
            st.session_state["q"] = s
    q = st.text_input("Your question", key="q", placeholder="e.g. Did anyone come back twice?")
    if q:
        txt, eng = answer(ix, q)
        st.markdown(txt)
        st.caption("answered by " + ("Gemini, grounded on the index" if eng == "llm" else "the offline query engine"))

with tabs["🔎 Search frames"]:
    mode = st.radio("Search by", ["Object", "Time", "Words in the caption"], horizontal=True)
    rows = []
    if mode == "Object":
        o = st.text_input("Object", "person", help="person, car, truck, SUV, a colour like blue, or a make like F150")
        rows = ix.frames_with_object(o) if o else []
    elif mode == "Time":
        a, b = st.slider("Time of day (hours)", 0.0, 24.0, (0.0, 24.0), step=0.25)
        rows = ix._rows("SELECT * FROM frames WHERE ts_sec BETWEEN ? AND ? ORDER BY ts_sec",
                        (int(a * 3600), int(b * 3600)))
    else:
        w = st.text_input("Words", "hoodie" if is_demo else "person")
        rows = ix.search(w) if w else []
    st.caption(f"{len(rows)} frame(s)")
    if rows:
        df = pd.DataFrame(rows)
        df["caption"] = df["caption"].str.replace(r"\s*#\S+", "", regex=True)
        st.dataframe(df[["ts", "zone", "caption", "alt_m", "battery_pct", "source"]].rename(columns={
            "ts": "time", "alt_m": "altitude (m)", "battery_pct": "battery %"}),
            **STRETCH, hide_index=True, height=380)

if is_demo:
    with tabs["🎥 Other clip"]:
        for cfg in [c for c in CLIPS if c["name"] != "emergency"]:
            ann = ROOT / "data" / "annotated" / f"{cfg['name']}.mp4"
            raw = ROOT / cfg["video"]
            st.markdown(f"**{cfg['name'].title()}** · placed at {cfg['start_ts'][:5]}")
            if ann.exists() or raw.exists():
                st.video(str(ann if ann.exists() else raw))
            st.caption(cfg.get("note", ""))

with tabs["📋 Event log"]:
    st.caption("Every time an object appears, moves or changes what it is doing, the agent writes one line.")
    flt = st.text_input("Filter", placeholder="e.g. garage, truck, hoodie")
    evs = [e for e in ix.events() if not flt or flt.lower() in e["message"].lower()]
    for e in evs[:300]:
        st.markdown(f"<div class='logrow'><b>{e['ts'][:5]}</b> &nbsp; {e['message']}</div>", unsafe_allow_html=True)
    with st.expander("Objects the agent remembers"):
        st.dataframe(pd.DataFrame([{"id": e["entity_id"], "object": e["label"], "seen": e["sightings"],
                                    "visits at": ", ".join(v["enter"][:5] for v in e["visits"]),
                                    "known": bool(e["known"]), "flagged": bool(e["flagged"])} for e in ents]),
                     **STRETCH, hide_index=True)

with tabs["🧪 Try it live"]:
    st.markdown("No video? Type what the drone sees, one frame per line: `HH:MM | zone | description`.")
    st.caption("zones: " + ", ".join(ZONES))
    default = ("00:00 | main_gate | person in red hoodie standing near main gate\n"
               "00:01 | main_gate | person in red hoodie standing near main gate\n"
               "00:02 | main_gate | person in red hoodie standing near main gate\n"
               "00:04 | perimeter_fence | person in black jacket climbing perimeter fence")
    text = st.text_area("Frames", default, height=150)
    if st.button("Run the agent", type="primary"):
        ag = DroneSecurityAgent()
        frames = []
        for i, line in enumerate(l for l in text.splitlines() if l.strip()):
            try:
                ts, zn, cap = [p.strip() for p in line.split("|", 2)]
                if zn not in ZONES:
                    raise ValueError(f"unknown zone '{zn}'")
                ts = ts if ts.count(":") == 2 else ts + ":00"
                frames.append(Frame(i + 1, ts, cap, Telemetry(ts, zn, ZONES[zn]["lat"], ZONES[zn]["lon"], 40.0, 0.0, 80.0)))
            except Exception as ex:
                st.error(f"line {i + 1}: {ex}")
        frames.sort(key=lambda f: f.sec)
        for r in ag.run(frames):
            for ev in r.events:
                st.markdown(f"🟢 {ev.message}")
            for a in r.alerts:
                c = SEV_COLOR.get(a.severity, "#888")
                st.markdown(f"<div class='card' style='--c:{c}'><span class='sev' style='background:{c}'>{a.severity}</span>"
                            f"<div class='msg'>{a.message}</div><div class='rec'>➜ {a.recommendation}</div></div>",
                            unsafe_allow_html=True)

# ------------------------------------------------------------------ how it works
with st.expander("⚙️ How it works, in short"):
    st.markdown("""
1. **See.** Video is sampled at 12 fps. YOLO11 finds people and vehicles; ByteTrack keeps the same ID on each object across frames. The drone's own motion is subtracted so parked cars don't look like they're driving.
2. **Remember.** Each object becomes an *entity* with its visits, how long it stayed in a zone, and whether it is known (e.g. a resident's car) or already flagged. That's how the agent can say "this truck came twice today" or "the person flagged at midnight is back".
3. **Decide.** Eight plain rules turn that memory into alerts: loitering at night, perimeter breach, restricted zone after hours, after-hours vehicle, repeat visitor, flagged person returns, low drone battery, emergency vehicles. Rules, not an LLM, so every alert is predictable and tested.
4. **Add context.** Every alert gets a 0–100 risk score with the reasons spelled out (sensitive zone, night time, climbing, already flagged today, known resident's car, expected delivery). Alerts about the same object or moment are merged into one **incident** with a timeline, an evidence snapshot and recommended actions, so you read one story instead of many pings.
5. **Index.** Every frame, detection, event and alert goes into SQLite with full-text search, so you can query by time, object or words.
6. **Answer.** Questions are answered from that index; with a Gemini key the answer is written by an LLM grounded on the same data.

*Demo data:* a scripted day plus two Pexels drone clips; clock times on the clips are simulated, and the emergency-vehicle caption is a manual keyframe note standing in for a vision-language model.
""")

st.markdown("<div class='foot'>Built for the FlytBase Agentic AI assignment · footage: Pexels (free licence)</div>",
            unsafe_allow_html=True)
