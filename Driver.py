import cv2
import time
import numpy as np
import mediapipe as mp
import streamlit as st
import tempfile
import os
import threading
import winsound                          # Windows buzzer
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av                                # Frame handling for webrtc

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@600;700&family=Inter:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0d0d0d;
        color: #e0e0e0;
    }
    .main { background-color: #0d0d0d; }

    h1, h2, h3 {
        font-family: 'Rajdhani', sans-serif;
        letter-spacing: 1px;
    }

    .alert-box {
        background: linear-gradient(135deg, #ff1a1a22, #ff000011);
        border: 2px solid #ff3333;
        border-radius: 12px;
        padding: 18px 24px;
        margin: 12px 0;
        font-family: 'Rajdhani', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #ff4444;
        text-align: center;
        animation: pulse 1s infinite;
    }
    @keyframes pulse {
        0%   { box-shadow: 0 0 0px #ff3333; }
        50%  { box-shadow: 0 0 20px #ff3333; }
        100% { box-shadow: 0 0 0px #ff3333; }
    }

    .safe-box {
        background: linear-gradient(135deg, #00ff8822, #00ff0011);
        border: 2px solid #00cc66;
        border-radius: 12px;
        padding: 18px 24px;
        margin: 12px 0;
        font-family: 'Rajdhani', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #00ff88;
        text-align: center;
    }

    .metric-card {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-label {
        font-size: 12px;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        font-family: 'Rajdhani', sans-serif;
        font-size: 32px;
        font-weight: 700;
        color: #e0e0e0;
    }

    .stSlider > div { color: #e0e0e0; }
    .stButton>button {
        background: linear-gradient(135deg, #1a1a3e, #2a2a5e);
        color: #00aaff;
        border: 1px solid #00aaff44;
        border-radius: 8px;
        font-family: 'Rajdhani', sans-serif;
        font-size: 16px;
        letter-spacing: 1px;
        padding: 10px 24px;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #002244, #003366);
        border-color: #00aaff;
        box-shadow: 0 0 12px #00aaff44;
    }

    div[data-testid="stSidebar"] {
        background-color: #111122;
        border-right: 1px solid #2a2a4a;
    }
    .sidebar-header {
        font-family: 'Rajdhani', sans-serif;
        font-size: 28px;
        font-weight: 700;
        color: #00aaff;
        text-align: center;
        margin-bottom: 4px;
    }
    .sidebar-sub {
        font-size: 11px;
        color: #555;
        text-align: center;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 20px;
    }
    hr { border-color: #2a2a4a; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  MEDIAPIPE SETUP
# ─────────────────────────────────────────────
BaseOptions        = mp.tasks.BaseOptions
FaceLandmarker     = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOpts = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode  = mp.tasks.vision.RunningMode

@st.cache_resource
def load_face_landmarker(model_path: str):
    """Load the MediaPipe FaceLandmarker once and cache it."""
    opts = FaceLandmarkerOpts(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,   # IMAGE mode — simpler & stateless
        num_faces=1,
    )
    return FaceLandmarker.create_from_options(opts)


# ─────────────────────────────────────────────
#  EAR LOGIC  (unchanged from original)
# ─────────────────────────────────────────────
LEFT_EYE  = [33,  160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(eye_idx, landmarks, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_idx]
    vertical   = euclidean(pts[1], pts[5]) + euclidean(pts[2], pts[4])
    horizontal = euclidean(pts[0], pts[3])
    if horizontal < 1e-5:
        return 0.0
    return vertical / (2.0 * horizontal)


def process_frame(frame: np.ndarray, landmarker):
    """Run drowsiness detection on one BGR frame. Returns annotated frame + EAR."""
    h, w = frame.shape[:2]
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result   = landmarker.detect(mp_image)

    ear = None
    if result.face_landmarks:
        lm = result.face_landmarks[0]

        # Draw eye contours
        for idx in LEFT_EYE + RIGHT_EYE:
            x = int(lm[idx].x * w)
            y = int(lm[idx].y * h)
            cv2.circle(frame, (x, y), 2, (0, 255, 180), -1)

        left_ear  = eye_aspect_ratio(LEFT_EYE,  lm, w, h)
        right_ear = eye_aspect_ratio(RIGHT_EYE, lm, w, h)
        ear       = (left_ear + right_ear) / 2.0

    return frame, ear


# ─────────────────────────────────────────────
#  THREAD-SAFE SHARED STATE
#  WebRTC callback runs in a background thread;
#  DrowsinessState bridges it safely to the
#  Streamlit main thread via a Lock.
# ─────────────────────────────────────────────aa
class DrowsinessState:
    def __init__(self):
        self._lock            = threading.Lock()
        self.ear              = None
        self.drowsy           = False
        self.alert_count      = 0
        self.eye_close_start  = None
        self.last_beep_time   = 0.0      # cooldown tracker

    def update(self, ear, ear_thresh, closed_time):
        """Called from the WebRTC thread every frame."""
        with self._lock:
            self.ear = ear
            if ear is not None:
                if ear < ear_thresh:
                    if self.eye_close_start is None:
                        self.eye_close_start = time.time()
                    elif time.time() - self.eye_close_start > closed_time:
                        if not self.drowsy:          # just became drowsy — count once
                            self.alert_count += 1
                        self.drowsy = True
                else:
                    self.eye_close_start = None
                    self.drowsy = False
            else:
                self.drowsy = False

    def snapshot(self):
        """Called from the Streamlit main thread to read state safely."""
        with self._lock:
            return self.ear, self.drowsy, self.alert_count


# One global instance per session
if "drowsy_state" not in st.session_state:
    st.session_state.drowsy_state = DrowsinessState()


# ─────────────────────────────────────────────
#  BUZZER  (non-blocking, cooldown-gated)
#  winsound.Beep() is synchronous/blocking so
#  we always fire it in a daemon thread to
#  avoid dropping video frames.
# ─────────────────────────────────────────────
BEEP_COOLDOWN = 3.0   # seconds between beeps


def trigger_buzzer(state: DrowsinessState):
    """Fire a beep only if the cooldown has elapsed."""
    now = time.time()
    with state._lock:
        if now - state.last_beep_time < BEEP_COOLDOWN:
            return
        state.last_beep_time = now
    threading.Thread(
        target=lambda: winsound.Beep(1000, 800),   # 1000 Hz for 800 ms
        daemon=True
    ).start()


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-header">🚗 DrowseGuard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Driver Safety System</div>', unsafe_allow_html=True)
    st.markdown("---")

    model_path = st.text_input(
        "face_landmarker.task path",
        value=r"C:\Users\Piyush\Downloads\face_landmarker.task",
        help="Full path to the MediaPipe .task model file on your machine.",
    )

    st.markdown("#### ⚙️ Sensitivity Settings")
    ear_thresh  = st.slider("EAR Threshold", 0.10, 0.40, 0.25, 0.01,
                            help="Eye Aspect Ratio below this = eye closed")
    closed_time = st.slider("Alert Delay (seconds)", 1.0, 5.0, 2.0, 0.5,
                            help="How long eyes must be closed before alert")

    st.markdown("---")
    st.markdown("#### 📖 How EAR works")
    st.markdown("""
The **Eye Aspect Ratio** measures how open your eye is:

```
EAR = (v1 + v2) / (2 × h)
```

- `v1`, `v2` = vertical distances  
- `h` = horizontal distance  

A low EAR means the eye is **closing**.
""")

    st.markdown("---")
    st.caption("Built with MediaPipe + Streamlit + WebRTC")


# ─────────────────────────────────────────────
#  MAIN HEADER
# ─────────────────────────────────────────────
st.markdown("# 🚗 Driver Drowsiness Detection")
st.markdown("Upload a video or use your **webcam** for real-time fatigue monitoring.")

tab_video, tab_webcam = st.tabs(["📁 Upload Video", "📷 Live Webcam"])


# ══════════════════════════════════════════════
#  TAB 1 – UPLOAD VIDEO  (unchanged from original)
# ══════════════════════════════════════════════
with tab_video:
    uploaded = st.file_uploader("Upload a driving video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded:
        if not os.path.exists(model_path):
            st.error(f"❌ Model file not found: `{model_path}`  \nPlease update the path in the sidebar.")
        else:
            landmarker = load_face_landmarker(model_path)

            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded.read())
            tfile.flush()

            cap          = cv2.VideoCapture(tfile.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_src      = cap.get(cv2.CAP_PROP_FPS) or 30

            col_vid, col_info = st.columns([3, 1])

            with col_vid:
                stframe = st.empty()

            with col_info:
                st.markdown("#### 📊 Live Stats")
                ear_placeholder    = st.empty()
                status_placeholder = st.empty()
                alert_count_ph     = st.empty()
                progress_bar       = st.progress(0)

            # Video-tab local state (independent from webcam state)
            eye_close_start = None
            alert_count     = 0
            frame_idx       = 0

            stop_btn = st.button("⏹ Stop Processing")

            while cap.isOpened() and not stop_btn:
                ret, frame = cap.read()
                if not ret:
                    break

                frame, ear = process_frame(frame, landmarker)
                frame_idx += 1
                progress_bar.progress(min(frame_idx / max(total_frames, 1), 1.0))

                drowsy = False
                if ear is not None:
                    if ear < ear_thresh:
                        if eye_close_start is None:
                            eye_close_start = time.time()
                        elif time.time() - eye_close_start > closed_time:
                            drowsy = True
                            alert_count += 1
                            cv2.putText(frame, "DROWSINESS ALERT!",
                                        (30, 80), cv2.FONT_HERSHEY_DUPLEX,
                                        1.3, (0, 0, 255), 3)
                    else:
                        eye_close_start = None

                    # EAR bar overlay
                    bar_h = int(ear * 300)
                    cv2.rectangle(frame,
                                  (frame.shape[1]-30, frame.shape[0]-10),
                                  (frame.shape[1]-10, frame.shape[0]-10-bar_h),
                                  (0, 200, 100) if ear >= ear_thresh else (0, 0, 255), -1)

                    ear_placeholder.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-label">EAR</div>'
                        f'<div class="metric-value" style="color:{"#00ff88" if ear>=ear_thresh else "#ff4444"}">'
                        f'{ear:.3f}</div></div>', unsafe_allow_html=True
                    )

                if drowsy:
                    status_placeholder.markdown(
                        '<div class="alert-box">⚠️ DROWSY ALERT!</div>', unsafe_allow_html=True)
                elif ear is not None:
                    status_placeholder.markdown(
                        '<div class="safe-box">✅ ALERT & AWAKE</div>', unsafe_allow_html=True)

                alert_count_ph.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">Alerts Triggered</div>'
                    f'<div class="metric-value" style="color:#ffaa00">{alert_count}</div>'
                    f'</div>', unsafe_allow_html=True
                )

                stframe.image(frame, channels="BGR", use_column_width=True)

            cap.release()
            os.unlink(tfile.name)
            st.success(f"✅ Processing complete. Total drowsiness alerts: **{alert_count}**")


# ══════════════════════════════════════════════
#  TAB 2 – LIVE WEBCAM  (streamlit-webrtc)
# ══════════════════════════════════════════════
with tab_webcam:
    st.markdown("### 📷 Live Webcam — Real-Time Drowsiness Monitor")
    st.info("Click **START** below and allow browser camera access. Detection runs continuously on every frame.")

    if not os.path.exists(model_path):
        st.error(f"❌ Model file not found: `{model_path}`\nUpdate the path in the sidebar.")
    else:
        # Load landmarker once (cached) — safe to use across threads in IMAGE mode
        landmarker_cam = load_face_landmarker(model_path)
        state          = st.session_state.drowsy_state

        # Capture sidebar widget values into plain Python variables.
        # The WebRTC callback is a closure; capturing locals avoids holding
        # Streamlit widget references inside a non-main thread (causes crashes).
        _ear_thresh  = ear_thresh
        _closed_time = closed_time

        # ── WebRTC video callback ─────────────────────────────────────────
        # Called by streamlit-webrtc for EVERY incoming camera frame.
        # Must be fast — heavy work (MediaPipe) happens inside process_frame().
        def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
            bgr = frame.to_ndarray(format="bgr24")          # av frame → numpy BGR

            annotated, ear = process_frame(bgr, landmarker_cam)

            # Update shared state (thread-safe lock inside .update())
            state.update(ear, _ear_thresh, _closed_time)

            # Trigger buzzer if drowsy — non-blocking, cooldown-gated
            if state.drowsy:
                trigger_buzzer(state)

            # Burn status text directly onto video so it's visible in the feed
            if ear is not None:
                label     = "DROWSY!" if state.drowsy else "AWAKE"
                color_bgr = (0, 0, 255) if state.drowsy else (0, 255, 140)

                cv2.putText(annotated, f"EAR: {ear:.3f}", (20, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, color_bgr, 2)
                cv2.putText(annotated, label, (20, 80),
                            cv2.FONT_HERSHEY_DUPLEX, 1.1, color_bgr, 2)

                if state.drowsy:
                    # Bold red alert banner on video frame
                    cv2.putText(annotated, "DROWSINESS ALERT!",
                                (30, 130), cv2.FONT_HERSHEY_DUPLEX,
                                1.3, (0, 0, 255), 3)

                # EAR bar on right edge of frame (same as video tab)
                bar_h = int(ear * 300)
                h_f   = annotated.shape[0]
                w_f   = annotated.shape[1]
                cv2.rectangle(annotated,
                              (w_f - 30, h_f - 10),
                              (w_f - 10, h_f - 10 - bar_h),
                              (0, 200, 100) if ear >= _ear_thresh else (0, 0, 255), -1)
            else:
                # No face — warn on frame
                cv2.putText(annotated, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.8, (80, 80, 80), 2)

            return av.VideoFrame.from_ndarray(annotated, format="bgr24")  # numpy → av

        # ── RTC config — STUN server for NAT traversal on real networks ──
        rtc_config = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )

        # ── Launch the WebRTC streamer ────────────────────────────────────
        # SENDRECV: browser sends camera frames → server annotates → browser displays.
        # async_processing=True: prevents the callback from blocking the event loop,
        # keeping the UI responsive even during heavy MediaPipe inference.
        ctx = webrtc_streamer(
            key="drowsiness-detector",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_config,
            video_frame_callback=video_frame_callback,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        # ── Live stats panel ──────────────────────────────────────────────
        # Polls DrowsinessState every 0.5 s via st.empty() placeholders.
        # Runs in the Streamlit main thread, decoupled from the WebRTC thread.
        if ctx.state.playing:
            st.markdown("#### 📊 Live Stats")
            col1, col2, col3 = st.columns(3)

            with col1:
                ear_ph = st.empty()
            with col2:
                status_ph = st.empty()
            with col3:
                count_ph = st.empty()

            st.markdown("---")
            tips_ph = st.empty()

            # Polling loop — refreshes the UI while the stream is active.
            # 0.5 s interval = 2 Hz which is plenty for a status dashboard.
            while ctx.state.playing:
                ear_val, is_drowsy, alerts = state.snapshot()

                # ── EAR metric card ──
                if ear_val is not None:
                    ear_color = "#00ff88" if ear_val >= _ear_thresh else "#ff4444"
                    ear_ph.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-label">EAR Score</div>'
                        f'<div class="metric-value" style="color:{ear_color}">{ear_val:.3f}</div>'
                        f'</div>', unsafe_allow_html=True
                    )
                else:
                    ear_ph.markdown(
                        '<div class="metric-card">'
                        '<div class="metric-label">EAR Score</div>'
                        '<div class="metric-value" style="color:#555">--</div>'
                        '</div>', unsafe_allow_html=True
                    )

                # ── Status card ──
                if is_drowsy:
                    status_ph.markdown(
                        '<div class="alert-box">⚠️ DROWSY ALERT!</div>',
                        unsafe_allow_html=True
                    )
                elif ear_val is not None:
                    status_ph.markdown(
                        '<div class="safe-box">✅ ALERT & AWAKE</div>',
                        unsafe_allow_html=True
                    )
                else:
                    status_ph.markdown(
                        '<div class="metric-card" style="color:#888">😶 No face detected</div>',
                        unsafe_allow_html=True
                    )

                # ── Alert counter ──
                count_ph.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">Alerts Triggered</div>'
                    f'<div class="metric-value" style="color:#ffaa00">{alerts}</div>'
                    f'</div>', unsafe_allow_html=True
                )

                # ── Contextual safety tip ──
                if is_drowsy:
                    tips_ph.error("🛑 Please pull over and rest immediately. Do not continue driving.")
                elif ear_val is not None and ear_val < _ear_thresh + 0.03:
                    tips_ph.warning("⚠️ EAR is near the threshold — stay alert!")
                else:
                    tips_ph.empty()

                time.sleep(0.5)   # 2 Hz polling — smooth UI without hammering the thread