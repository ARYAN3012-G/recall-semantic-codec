"""Recall demo:  streamlit run app.py   (reads results/ and demo/)"""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config("Recall", layout="wide")
st.title("Recall: semantic codec for lectures")
names = sorted(p.stem for p in (ROOT / "results").glob("*.json"))
if not names:
    st.error("No results yet. Run scripts/evaluate.py first.")
    st.stop()
name = st.sidebar.selectbox("Lecture", names, format_func=lambda s: s.replace("_", " ").title())
r = json.load(open(ROOT / "results" / f"{name}.json"))
log = json.load(open(ROOT / "demo" / f"{name}.recall.log.json"))
main, compact = r["systems"][:2]
c = st.columns(4)
c[0].metric("Package, lossless slides", f"{main['bytes'] / 1000:.0f} KB")
c[1].metric("Package, compact slides", f"{compact['bytes'] / 1000:.0f} KB")
c[2].metric("Lip movement match", f"{main['lip_correlation']:.2f}")
c[3].metric("Decode time / video time", f"{r['decoder']['real_time_factor']:.1f}x")
a, b = st.columns(2)
a.subheader("Original"); a.video(str(ROOT / "clips" / "originals" / f"{name}.mp4"))
b.subheader("AI reconstruction from the package"); b.video(str(ROOT / "demo" / f"{name}.mp4"))
st.subheader("Where the encoder spent its motion bytes")
st.image(str(ROOT / "results" / f"{name}_timeline.png"), width="stretch")
x, y = st.columns(2)
x.subheader("Bytes by content"); x.bar_chart(pd.Series(log["bytes"], name="bytes"), horizontal=True)
y.subheader("Error at important moments, same package size")
d = pd.DataFrame(r["allocation"]).pivot(index="extra", columns="method", values="important")
d.index.name = "motion sample bytes"
y.dataframe(d, width="stretch")
st.subheader("Against standard codecs")
st.dataframe(pd.DataFrame(r["systems"])[["system", "bytes", "slide_ssim", "identity", "lip_correlation", "pose_deg"]], width="stretch", hide_index=True)
st.caption("Clips: FOSDEM 2021, CC BY 2.0 BE. The speaker in the reconstruction is AI-generated from one stored image and motion data.")
