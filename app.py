import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace

st.set_page_config(page_title="Emotion Recognition", layout="centered")

st.title("🎭 Real-Time Emotion Recognition")
st.write("Detect emotions from an uploaded image or your webcam.")

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Sidebar choice
option = st.sidebar.radio("Choose Input Method", ["Upload Image", "Use Webcam"])

def detect_emotions(frame):
    """Detect emotions in a given image frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        face_roi = rgb[y:y + h, x:x + w]

        # Analyze with DeepFace
        result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
        emotion = result[0]['dominant_emotion']

        # Draw on frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(frame, emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    return frame

# ========== Upload Image ==========
if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Convert uploaded file to image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)

        st.image(frame, channels="BGR", caption="Uploaded Image")

        # Process & detect emotions
        result_frame = detect_emotions(frame)
        st.image(result_frame, channels="BGR", caption="Detected Emotions")

# ========== Webcam ==========
elif option == "Use Webcam":
    st.write("Click below to start your webcam feed:")
    run = st.checkbox("Start Webcam")

    if run:
        # Streamlit built-in webcam capture
        picture = st.camera_input("Take a photo")

        if picture:
            # Convert photo to OpenCV image
            file_bytes = np.asarray(bytearray(picture.getbuffer()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, 1)

            st.image(frame, channels="BGR", caption="Webcam Capture")

            # Process & detect emotions
            result_frame = detect_emotions(frame)
            st.image(result_frame, channels="BGR", caption="Detected Emotions")
