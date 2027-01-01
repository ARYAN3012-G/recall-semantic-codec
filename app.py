"""Live demo: give Recall a lecture video, get the small package and the rebuilt video.   streamlit run app.py"""
import atexit
import shutil
import tempfile
import threading
import time
from pathlib import Path
import cv2
import streamlit as st
from recall.decode import decode, load
from recall.encode import BudgetTooSmall, analyse, pack
from recall.layout import suggest_box
from recall.media import ffmpeg, probe

ROOT = Path(__file__).resolve().parent
SAMPLES = {"Query optimization": "query_optimization", "Theatre registers": "theatre_registers", "Oracle migration": "oracle_migration"}
PARTS = {"slides": "Slides", "speech": "Speech", "mouth_motion": "Mouth motion", "reference": "Speaker picture", "motion_samples": "Head motion", "manifest_and_container": "Transcript and timing"}
kb = lambda b: f"{b / 1000:,.0f} KB"
st.set_page_config("Recall live demo", layout="wide")
st.markdown("<style>.block-container{max-width:1200px;padding-top:3rem}h1{letter-spacing:-.02em}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the AI models. This happens once.")
def models():
    from recall.face import Portrait
    return Portrait(), threading.Lock()


def folder():
    """One private working folder for each browser session."""
    if "dir" not in st.session_state:
        st.session_state.dir = tempfile.mkdtemp(prefix="recall_")
        atexit.register(shutil.rmtree, st.session_state.dir, ignore_errors=True)
    return Path(st.session_state.dir)


def info(path):
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return n / fps if cap.isOpened() and fps > 0 and n > 0 else 0


def prepare(src, start, length):
    """Cut the chosen part and give it a standard form: at most 1280 wide, 25 frames per second, one sound channel."""
    out = folder() / "input.mp4"
    ffmpeg("-ss", start, "-i", src, "-t", length, "-map", "0:v:0", "-map", "0:a:0", "-vf", "scale='trunc(min(1280,iw)/2)*2':-2,setsar=1", "-r", 25, "-c:v", "libx264", "-crf", 14,
           "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ac", 1, "-movflags", "+faststart", out)
    return out


def rebuild(package, out, bar):
    portrait, lock = models()
    with lock:
        return decode(package, out, portrait, progress=lambda p: bar.progress(min(1., p), f"Rebuilding the video: {p:.0%}"))


st.title("Recall live demo")
st.write("Give it a lecture video. Recall makes one small file, then rebuilds the video from that file alone. Everything runs on this computer.")
new, opened = st.tabs(["New lecture", "Open a .recall file"])

with new:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("1. Choose a video")
        up = st.file_uploader("Lecture video with slides, one speaker in a fixed box, and English speech", type=["mp4", "mov", "mkv", "webm"])
        sample = st.selectbox("Or use a sample lecture", list(SAMPLES), index=None, placeholder="Choose a sample", disabled=up is not None)
    key = (up.file_id, up.name) if up else sample
    if key and st.session_state.get("key") != key:
        src = folder() / ("upload" + Path(up.name).suffix.lower()) if up else ROOT / "clips/originals" / f"{SAMPLES[sample]}.mp4"
        if up:
            with open(src, "wb") as f:
                shutil.copyfileobj(up, f)
        st.session_state.update(key=key, src=str(src), cut=None, result=None)
    if not key:
        st.session_state.update(key=None, cut=None, result=None)
    total = info(st.session_state.src) if key else 0
    if key and total < 5:
        st.error("This video cannot be read, or it is shorter than 5 seconds. Try an MP4 file.")
    elif key:
        with left:
            length = st.slider("Seconds to use", 5, int(min(90, total)), int(min(20, total))) if total >= 6 else int(total)
            start = st.slider("Start at second", 0, int(total - length), 0) if total - length >= 1 else 0
            st.caption(f"Expect about {round((length * 3.3 + 25) / 10) * 10} seconds in total on a laptop RTX 4070.")
        if st.session_state.cut != (start, length):
            try:
                with st.spinner("Cutting the video and looking for the speaker…"):
                    path = prepare(st.session_state.src, start, length)
                    box, sure = suggest_box(path)
                st.session_state.update(cut=(start, length), box=box, sure=sure, result=None, run=st.session_state.get("run", 0) + 1)
            except RuntimeError as e:
                st.session_state.cut = None
                st.error("This video could not be prepared. It needs both picture and sound." if "matches no streams" in str(e) else f"This video could not be prepared. {e}")
        if st.session_state.cut:
            path = folder() / "input.mp4"
            _, W, H = probe(path)
            box, n = st.session_state.box, st.session_state.run
            with right:
                st.subheader("2. Check the speaker box")
                if box is None:
                    st.warning("No speaker was found in most of this part. Set the box by hand, or choose another part.")
                    box = [int(W * .75), int(H * .75), int(W * .25), int(H * .25)]
                elif not st.session_state.sure:
                    st.info("A face was found, but not the borders of its box. Please adjust it.")
                spot = st.empty()
                x0, x1 = st.slider("Left and right edge", 0, W, (box[0], box[0] + box[2]), key=f"x{n}")
                y0, y1 = st.slider("Top and bottom edge", 0, H, (box[1], box[1] + box[3]), key=f"y{n}")
                cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, length * 12); shot = cap.read()[1]
                cv2.rectangle(shot, (x0, y0), (x1 - 1, y1 - 1), (52, 177, 242), 4)
                spot.image(shot, channels="BGR", width="stretch")
            st.subheader("3. Make the package")
            a, b = st.columns(2, gap="large")
            quality = a.radio("Slides", [101, 90], format_func=lambda q: "Lossless" if q > 100 else "Smaller, almost lossless", horizontal=True)
            extra = b.select_slider("Head motion data", [500, 1000, 2000, 4000], 1000, format_func=lambda v: f"{v:,} bytes")
            limit = b.number_input("Maximum package size in KB (optional)", min_value=1, value=None, placeholder="No limit")
            if min(x1 - x0, y1 - y0) < 60:
                st.warning("The speaker box is too small. Make it at least 60 pixels wide and high.")
            elif st.button("Encode and rebuild", type="primary"):
                st.session_state.result = None
                bar = st.progress(0., "Starting…")
                try:
                    portrait, lock = models()
                    bar.progress(0., "Encoding: finding slides, words and face motion…")
                    t = time.time()
                    with lock:
                        found = analyse(path, [x0, y0, x1 - x0, y1 - y0], portrait, slide_quality=quality)
                    try:
                        pack(found, 0)
                    except BudgetTooSmall as e:
                        need = e.need
                    data, log = pack(found, int(limit * 1000) if limit else need + extra)
                    log["seconds"] = time.time() - t
                    (folder() / "lecture.recall").write_bytes(data)
                    log["decode"] = rebuild(folder() / "lecture.recall", folder() / "rebuilt.mp4", bar)
                    log["words"] = " ".join(w["w"] for w in found["words"])
                    st.session_state.result = log
                except BudgetTooSmall as e:
                    st.error(f"{limit} KB is too small. This part needs at least {e.need / 1000:,.1f} KB, so nothing was dropped and no package was made. Raise the limit, choose smaller slides, or use fewer seconds.")
                except RuntimeError as e:
                    st.error("No face was found inside the speaker box. Move the box and try again." if "No face" in str(e) else f"This lecture could not be processed. {e}")
                finally:
                    bar.empty()
    r = st.session_state.get("result")
    if r:
        st.divider()
        st.header(f"{kb(r['total'])} for {r['decode']['frames'] / 25:.0f} seconds of lecture")
        a, b = st.columns(2)
        a.subheader("Your video"); a.video(str(folder() / "input.mp4"))
        b.subheader("Rebuilt by AI"); b.video(str(folder() / "rebuilt.mp4"))
        if r["decode"]["frozen_frames"]:
            st.warning(f"{r['decode']['frozen_frames']} frames show a still picture because the face could not be rendered.")
        a, b = st.columns(2)
        a.subheader("What is in the package")
        a.table({"Part": list(PARTS.values()), "KB": [f"{r['bytes'][k] / 1000:,.1f}" for k in PARTS]})
        b.subheader("How it went")
        b.write(f"Different slide pictures found: {r['checks']['slide_states']}. Encoding took {r['seconds']:.0f} s and rebuilding took {r['decode']['seconds']:.0f} s.")
        b.write("The slides are bit-exact copies of the detected slide pictures." if r["checks"]["slides_lossless"] else "The slides are almost lossless.")
        with b.expander("Words found in the speech"):
            st.write(r["words"] or "No speech was recognised.")
        a, b, _ = st.columns([1, 1, 2])
        a.download_button("Download the .recall file", (folder() / "lecture.recall").read_bytes(), "lecture.recall")
        b.download_button("Download the rebuilt video", (folder() / "rebuilt.mp4").read_bytes(), "rebuilt.mp4")
        st.caption("The speaker in the rebuilt video is an AI reconstruction that replays the original talk. Use only videos you have permission to use.")

with opened:
    st.write("This shows that the decoder needs only the package. It never sees the original video.")
    pk = st.file_uploader("A .recall file", type=["recall"])
    if pk and st.button("Rebuild the video", type="primary"):
        p = folder() / "opened.recall"
        p.write_bytes(pk.getvalue())
        bar = st.progress(0., "Starting…")
        try:
            load(p)
            d = rebuild(p, folder() / "opened.mp4", bar)
            st.session_state.opened = (pk.file_id, d, len(pk.getvalue()))
        except Exception as e:                                # a damaged or unrelated file
            st.session_state.opened = None
            st.error(f"This is not a readable .recall file. {type(e).__name__}")
        finally:
            bar.empty()
    o = st.session_state.get("opened")
    if pk and o and o[0] == pk.file_id:
        st.subheader(f"Rebuilt from {kb(o[2])} in {o[1]['seconds']:.0f} s")
        st.video(str(folder() / "opened.mp4"))
