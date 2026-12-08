
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
from ultralytics import YOLO
from openai import OpenAI

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="BANUCHI TRAFFIC",
    page_icon="🚗",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: #080b12;
    color: white;
}
h1, h2, h3 {
    color: #00e5ff !important;
}
.stButton button {
    background: #00bcd4;
    color: black;
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.title("🚗 BANUCHI TRAFFIC")
st.subheader("AI-Powered Car Detection & Tracking System")

st.write(
    "Upload a traffic image or video. "
    "This application detects and tracks cars only."
)

# ---------------- LOAD YOLO MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# COCO class 2 = Car
CAR_CLASS = 2

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Settings")
confidence = st.sidebar.slider(
    "Detection Confidence",
    0.10, 1.00, 0.35, 0.05
)

st.sidebar.info(
    "Detection classes: Cars only\n\n"
    "Bikes, buses, trucks and people are ignored."
)

# ---------------- INPUT ----------------
uploaded_file = st.file_uploader(
    "Upload Traffic Image or Video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
)

if uploaded_file:

    file_ext = os.path.splitext(uploaded_file.name)[1].lower()

    # =================================================
    # IMAGE DETECTION
    # =================================================
    if file_ext in [".jpg", ".jpeg", ".png"]:

        st.subheader("🖼️ Car Detection")

        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        if st.button("🚀 Detect Cars"):

            with st.spinner("Detecting cars..."):

                results = model.predict(
                    image_array,
                    classes=[CAR_CLASS],
                    conf=confidence,
                    verbose=False
                )

                result = results[0]
                annotated = image_array.copy()

                car_count = 0

                if result.boxes is not None:
                    for box in result.boxes:

                        x1, y1, x2, y2 = map(
                            int, box.xyxy[0].tolist()
                        )

                        score = float(box.conf[0])
                        car_count += 1

                        cv2.rectangle(
                            annotated,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 255),
                            3
                        )

                        label = f"Car {car_count} | {score:.2f}"

                        cv2.putText(
                            annotated,
                            label,
                            (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2
                        )

            col1, col2 = st.columns(2)

            with col1:
                st.image(image_array, caption="Original Image")

            with col2:
                st.image(
                    annotated,
                    caption="Detected Cars",
                    channels="RGB"
                )

            st.metric("Total Cars Detected", car_count)

            output_image = Image.fromarray(annotated)
            output_image.save("banuchi_detected_cars.jpg")

            with open("banuchi_detected_cars.jpg", "rb") as f:
                st.download_button(
                    "⬇️ Download Result",
                    f,
                    file_name="banuchi_detected_cars.jpg",
                    mime="image/jpeg"
                )

    # =================================================
    # VIDEO TRACKING
    # =================================================
    elif file_ext in [".mp4", ".avi", ".mov"]:

        st.subheader("🎥 Traffic Video Tracking")

        st.video(uploaded_file)

        st.caption(
            "Tracking uses ByteTrack to maintain car IDs "
            "between video frames."
        )

        if st.button("🚀 Start Car Tracking"):

            input_path = None
            output_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_ext
                ) as temp_input:
                    temp_input.write(uploaded_file.getvalue())
                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if not cap.isOpened() or width <= 0 or height <= 0:
                    raise ValueError("Unable to read this video.")

                if not fps or fps <= 0:
                    fps = 25.0

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:
                    output_path = temp_output.name

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError("Could not create output video.")

                progress = st.progress(0)
                status = st.empty()

                processed_frames = 0
                unique_car_ids = set()
                frame_car_counts = []

                while True:
                    ret, frame = cap.read()

                    if not ret:
                        break

                    results = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        classes=[CAR_CLASS],
                        conf=confidence,
                        verbose=False
                    )

                    result = results[0]
                    current_count = 0

                    if result.boxes is not None:
                        boxes = result.boxes

                        if boxes.id is not None:
                            ids = boxes.id.int().cpu().tolist()
                            coords = boxes.xyxy.int().cpu().tolist()
                            scores = boxes.conf.cpu().tolist()

                            for box, track_id, score in zip(
                                coords, ids, scores
                            ):
                                x1, y1, x2, y2 = box

                                current_count += 1
                                unique_car_ids.add(track_id)

                                cv2.rectangle(
                                    frame,
                                    (x1, y1),
                                    (x2, y2),
                                    (0, 255, 255),
                                    3
                                )

                                label = (
                                    f"Car ID: {track_id} "
                                    f"| {score:.2f}"
                                )

                                cv2.putText(
                                    frame,
                                    label,
                                    (x1, max(y1 - 10, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65,
                                    (0, 255, 255),
                                    2
                                )

                    frame_car_counts.append(current_count)

                    cv2.putText(
                        frame,
                        f"Cars in frame: {current_count}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    writer.write(frame)

                    processed_frames += 1

                    if total_frames > 0:
                        progress.progress(
                            min(processed_frames / total_frames, 1.0)
                        )

                    if processed_frames % 10 == 0:
                        status.write(
                            f"Processed {processed_frames} frames..."
                        )

                cap.release()
                writer.release()

                status.success("Car tracking completed!")

                st.subheader("📊 Traffic Analysis")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Unique Car IDs",
                    len(unique_car_ids)
                )

                col2.metric(
                    "Processed Frames",
                    processed_frames
                )

                col3.metric(
                    "Max Cars in One Frame",
                    max(frame_car_counts, default=0)
                )

                st.video(output_path)

                with open(output_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download Tracked Video",
                        f,
                        file_name="banuchi_traffic_tracking.mp4",
                        mime="video/mp4"
                    )

                # Save summary data for Groq
                st.session_state["traffic_stats"] = {
                    "unique_cars": len(unique_car_ids),
                    "frames": processed_frames,
                    "max_cars": max(frame_car_counts, default=0),
                    "average_cars": round(
                        sum(frame_car_counts) / len(frame_car_counts), 2
                    ) if frame_car_counts else 0
                }

            except Exception as e:
                st.error(f"Video processing error: {e}")

            finally:
                if 'cap' in locals():
                    cap.release()
                if 'writer' in locals():
                    writer.release()
                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

                # Keep output until the user can download it.
                # Streamlit session temporary files are cleaned up later.

# =================================================
# GROQ AI TRAFFIC REPORT
# =================================================

st.divider()
st.subheader("🤖 AI Traffic Report (Groq)")

st.write(
    "Generate an AI explanation of your car tracking results."
)

api_key = st.text_input(
    "Enter your Groq API Key",
    type="password",
    help="Your API key is used only for this session."
)

if st.button("Generate AI Traffic Report"):

    if not api_key:
        st.warning("Please enter your Groq API key.")

    elif "traffic_stats" not in st.session_state:
        st.warning("Please process a video first.")

    else:
        try:
            client = OpenAI(
                api_key=api_key,
                base_url="https://api.groq.com/openai/v1"
            )

            stats = st.session_state["traffic_stats"]

            prompt = f"""
            You are a traffic analysis assistant.

            Analyze these car tracking statistics:

            Unique tracked car IDs: {stats['unique_cars']}
            Processed frames: {stats['frames']}
            Maximum cars in one frame: {stats['max_cars']}
            Average cars per frame: {stats['average_cars']}

            Give a simple traffic report.
            Explain the observations and possible traffic conditions.
            Do not invent speed, accidents, or road conditions.
            """

            with st.spinner("Generating AI report..."):

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                )

            st.success("AI Report Generated!")
            st.write(response.choices[0].message.content)

        except Exception as e:
            st.error(f"Groq API Error: {e}")

# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<center>🚗 BANUCHI TRAFFIC | Built with Python, "
    "YOLO, Streamlit & Groq AI</center>",
    unsafe_allow_html=True
)
