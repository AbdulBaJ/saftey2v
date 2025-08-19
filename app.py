# app.py
# Run: streamlit run app.py
import time, math
from dataclasses import dataclass
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av, cv2
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh
from detection import PPEDetector, DetectorConfig

st.set_page_config(page_title="PPE Detection", layout="wide")

st.markdown("""
<style>
.block-container { padding-top: 0.8rem !important; padding-bottom: 0.6rem !important; }
h1 { margin-bottom: 0.2rem; }
</style>
""", unsafe_allow_html=True)

# -------- Sidebar & Nav --------
st.sidebar.title("Menu")
page = st.sidebar.radio("Go to", ["Live Detection", "About", "Settings"])

# -------- Global header --------
c1, c2 = st.columns([1, 6])
with c1:
    st.image("assets/logo.png", width=160)
with c2:
    st.markdown("<h1>PPE Detection Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# -------- Shared config (controls live + settings) --------
if page in ("Live Detection", "Settings"):
    # Collapsible parameters (arrow up/down)
    with st.sidebar.expander("Detection Parameters", expanded=False):
        st.caption("Adjust HSV ranges and yellow coverage thresholds.")
        y_low_h  = st.slider("Yellow Low H", 0, 179, 15)
        y_low_s  = st.slider("Yellow Low S", 0, 255, 40)
        y_low_v  = st.slider("Yellow Low V", 0, 255, 100)
        y_high_h = st.slider("Yellow High H", 0, 179, 45)
        y_high_s = st.slider("Yellow High S", 0, 255, 255)
        y_high_v = st.slider("Yellow High V", 0, 255, 255)

        helmet_pct = st.slider("Helmet % yellow threshold", 0.5, 15.0, 3.0, 0.5)
        vest_pct   = st.slider("Vest % yellow threshold",   0.5, 25.0, 5.0, 0.5)

    with st.sidebar.expander("Advanced", expanded=False):
        st.caption("Tracking and performance tuning.")
        match_dist = st.slider("Match distance (px)", 20, 200, 75, 5)
        ttl_secs   = st.slider("Track TTL (s)", 1, 10, 3, 1)
        show_debug = st.checkbox("Show yellow mask (debug)", value=False)
        res_choice = st.selectbox("Camera resolution", ["640x480", "1280x720", "360x270"], index=0)

    width, height = map(int, res_choice.split("x"))

    cfg = DetectorConfig(
        y_low_h=y_low_h, y_low_s=y_low_s, y_low_v=y_low_v,
        y_high_h=y_high_h, y_high_s=y_high_s, y_high_v=y_high_v,
        helmet_yellow_pct=helmet_pct, vest_yellow_pct=vest_pct,
    )
else:
    # Defaults when not on Live/Settings
    cfg = DetectorConfig()
    show_debug, width, height, match_dist, ttl_secs = False, 640, 480, 75, 3

# -------- Pages --------
if page == "Live Detection":
    st_autorefresh(interval=1000, limit=None, key="refresh")
    st.subheader("Camera Feed")

    @dataclass
    class TrackedObj:
        id: int
        type: str
        centroid: tuple
        last_seen: datetime

    class SafetyTransformer(VideoTransformerBase):
        def __init__(self, cfg, match_dist, ttl_secs, show_debug):
            self.detector = PPEDetector(cfg)
            self.match_dist = match_dist
            self.removal_ttl = timedelta(seconds=ttl_secs)
            self.tracked: list[TrackedObj] = []
            self.next_id = 1
            self.helmet_total = 0
            self.vest_total = 0
            self.debug_mask = None
            self.show_debug = show_debug
            self._last_t = time.time()
            self.fps = 0.0

        def _update_fps(self):
            now = time.time()
            dt = now - self._last_t
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps > 0 else (1.0 / dt)
            self._last_t = now

        def _match_or_add(self, det):
            cx, cy = det['centroid']
            dtype = det['type']
            best, best_d, best_idx = None, 1e9, -1
            for i, t in enumerate(self.tracked):
                if t.type != dtype:
                    continue
                d = math.hypot(cx - t.centroid[0], cy - t.centroid[1])
                if d < best_d:
                    best_d, best, best_idx = d, t, i

            now = datetime.now()
            if best is not None and best_d < self.match_dist:
                self.tracked[best_idx].centroid = (cx, cy)
                self.tracked[best_idx].last_seen = now
                return

            # new object
            tid = self.next_id; self.next_id += 1
            self.tracked.append(TrackedObj(tid, dtype, (cx, cy), now))
            if dtype == "helmet":
                self.helmet_total += 1
            elif dtype == "vest":
                self.vest_total += 1

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            bgr = frame.to_ndarray(format="bgr24")
            if self.show_debug:
                annotated, dets, dbg = self.detector.detect_ppe(bgr, return_debug=True)
                self.debug_mask = dbg.get("yellow_mask")
            else:
                annotated, dets = self.detector.detect_ppe(bgr)

            for d in dets:
                self._match_or_add(d)

            # purge expired
            now = datetime.now()
            self.tracked = [t for t in self.tracked if (now - t.last_seen) <= self.removal_ttl]

            # FPS overlay (optional)
            self._update_fps()
            # cv2.putText(annotated, f"FPS: {self.fps:.1f}", (10, 20),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    stream_col, summary_col = st.columns([7, 5])
    with stream_col:
        webrtc_ctx = webrtc_streamer(
            key="safety-detect",
            video_transformer_factory=lambda: SafetyTransformer(cfg, match_dist, ttl_secs, show_debug),
            media_stream_constraints={"video": {"width": width, "height": height}, "audio": False},
            async_processing=True
        )

        if show_debug and webrtc_ctx and webrtc_ctx.state.playing and webrtc_ctx.video_transformer:
            dbg = webrtc_ctx.video_transformer.debug_mask
            if dbg is not None:
                st.caption("Yellow mask (debug)")
                st.image(dbg, clamp=True, channels="GRAY", use_column_width=True)

    with summary_col:
        if webrtc_ctx and webrtc_ctx.state.playing and webrtc_ctx.video_transformer:
            vt = webrtc_ctx.video_transformer
            st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
            st.subheader("Detection Summary")
            st.metric("Helmets", vt.helmet_total)
            st.metric("Vests", vt.vest_total)
            st.metric("Total Detections", vt.helmet_total + vt.vest_total)
            # st.metric("FPS", f"{vt.fps:.1f}")

elif page == "About":
    st.subheader("📄 About This Project")
    st.write("""
Real-time detection of helmets & vests using MediaPipe + color segmentation.
Built with Streamlit + WebRTC. Adjustable thresholds and tracking to avoid double-counting.
Developed by KACST Research Team.
    """)

else:  # Settings
    st.subheader("⚙️ Settings")
    st.write("Use the controls in the left sidebar to tune thresholds, tracking, and resolution.")
    st.markdown("- Adjust HSV for yellow\n- Set % yellow thresholds for helmet/vest\n- Tune match distance and TTL\n- Toggle debug mask")
