# """Streamlit demo: image upload, webcam snapshot, video file.  Run locally:  streamlit run app.py
# (Streamlit does not run inside a Kaggle notebook; copy the export/ folder to your machine.)"""
# import tempfile

# import cv2
# import numpy as np
# import streamlit as st

# from ppe_inference import iter_video, predict_frame

# st.set_page_config(page_title="PPE compliance (helmet + vest)", layout="wide")
# st.title("PPE compliance - helmet and safety vest")
# st.caption("Workers come from a COCO person detector; PPE-to-person association is a geometric heuristic (not ground-truth-trained).")

# mode = st.sidebar.radio("Input", ["Upload image", "Webcam snapshot", "Video file"])
# conf = st.sidebar.slider("PPE confidence threshold", 0.05, 0.95, 0.30, 0.05)
# use_person = st.sidebar.checkbox("Use person detector (compliance decision)", True)


# def show(frame_bgr, container):
#     annotated_rgb, summary = predict_frame(frame_bgr, conf=conf, use_person_detector=use_person)
#     container.image(annotated_rgb, use_container_width=True)
#     return summary


# if mode == "Upload image":
#     up = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp"])
#     if up:
#         frame = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
#         if frame is None:
#             st.error("Could not decode this file as an image.")
#         else:
#             st.json(show(frame, st))
# elif mode == "Webcam snapshot":
#     shot = st.camera_input("Take a picture")
#     if shot:
#         st.json(show(cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR), st))
# else:
#     vid = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
#     stride = st.sidebar.number_input("Process every Nth frame", 1, 60, 5)
#     if vid and st.button("Process"):
#         tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
#         tmp.write(vid.read()); tmp.close()
#         slot, stat, counts = st.empty(), st.empty(), {"VIOLATION": 0, "COMPLIANT": 0, "UNVERIFIABLE": 0, "NO_PERSON_DETECTED": 0}
#         for i, annotated_rgb, summary in iter_video(tmp.name, stride=int(stride), conf=conf, use_person_detector=use_person):
#             slot.image(annotated_rgb, use_container_width=True)
#             counts[summary["overall_status"]] += 1
#             stat.write(f"frame {i} | {summary['overall_status']} | totals: {counts}")
"""PPE compliance demo (helmet + vest): image upload, webcam snapshot, video file.
Local:  streamlit run streamlit_app.py      Cloud: main file path = streamlit_app.py
"""
import os
import tempfile

import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="PPE compliance (helmet + vest)", layout="wide")

import ppe_inference                                   # noqa: E402  (after set_page_config)
from ppe_inference import iter_video, predict_frame    # noqa: E402

MAX_SIDE = 1600          # shrink very large uploads to protect the free tier's memory


@st.cache_resource(show_spinner="Loading models (first run only, can take a minute)...")
def load_models():
    return ppe_inference._load()                       # loads once per server process


def shrink(frame):
    h, w = frame.shape[:2]
    s = MAX_SIDE / max(h, w)
    return cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame


def decode(data: bytes):
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if frame is None else shrink(frame)


def run_and_show(frame_bgr, conf, use_person):
    annotated_rgb, summary = predict_frame(frame_bgr, conf=conf, use_person_detector=use_person)
    status = summary["overall_status"]
    {"COMPLIANT": st.success, "VIOLATION": st.error, "UNVERIFIABLE": st.warning,
     "NO_PERSON_DETECTED": st.info}[status](f"Overall status: {status}")
    st.image(annotated_rgb)
    for p in summary["persons"]:
        miss = ", ".join(p["missing"]) if p["missing"] else "none"
        st.write(f"**Person {p['person_id']}** - {p['status']} | missing: {miss}"
                 + (f" | cannot verify: {', '.join(p['unverifiable'])}" if p["unverifiable"] else ""))
    for n in summary["notes"]:
        st.caption(n)
    with st.expander("Full JSON summary"):
        st.json(summary)
    return summary


st.title("PPE compliance - helmet and safety vest")
st.caption("Prototype. Workers come from a COCO person detector and the worker-to-PPE link is a geometric heuristic, "
           "not a measured model. Missing PPE is inferred from missing detections. Do not use for real safety decisions.")
load_models()

mode = st.sidebar.radio("Input", ["Upload image", "Webcam snapshot", "Video file"])
conf = st.sidebar.slider("PPE confidence threshold", 0.05, 0.95, 0.20, 0.05)
use_person = st.sidebar.checkbox("Use person detector (compliance decision)", True)
st.sidebar.caption("Images are processed on the server and not stored by this app.")

if mode == "Upload image":
    up = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        frame = decode(up.read())
        st.error("Could not decode this file as an image.") if frame is None else run_and_show(frame, conf, use_person)
elif mode == "Webcam snapshot":
    shot = st.camera_input("Take a picture")
    if shot:
        frame = decode(shot.getvalue())
        st.error("Could not decode the snapshot.") if frame is None else run_and_show(frame, conf, use_person)
else:
    vid = st.file_uploader("Video (keep it short)", type=["mp4", "avi", "mov", "mkv"])
    stride = int(st.sidebar.number_input("Process every Nth frame", 1, 60, 10))
    max_frames = int(st.sidebar.number_input("Max frames to process", 1, 200, 40))
    if vid and st.button("Process"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(vid.read()); tmp.close()
        slot, stat = st.empty(), st.empty()
        counts = {"VIOLATION": 0, "COMPLIANT": 0, "UNVERIFIABLE": 0, "NO_PERSON_DETECTED": 0}
        try:
            for i, annotated_rgb, summary in iter_video(tmp.name, stride=stride, max_frames=max_frames,
                                                        conf=conf, use_person_detector=use_person):
                slot.image(annotated_rgb)
                counts[summary["overall_status"]] += 1
                stat.write(f"frame {i} | {summary['overall_status']} | totals: {counts}")
        except IOError as e:
            st.error(str(e))
        finally:
            os.unlink(tmp.name)
