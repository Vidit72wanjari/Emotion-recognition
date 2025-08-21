import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
import pandas as pd

st.set_page_config(page_title="Emotion Recognition", layout="centered")

st.title("🎭 Real-Time Emotion Recognition")
st.write("Detect emotions from an uploaded image or capture from your webcam.")

# Load Haar Cascade
@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

face_cascade = load_face_cascade()

# Emotion colors for better visualization
emotion_colors = {
    'angry': (0, 0, 255),      # Red
    'disgust': (0, 100, 0),    # Dark Green
    'fear': (128, 0, 128),     # Purple
    'happy': (0, 255, 0),      # Green
    'sad': (255, 0, 0),        # Blue
    'surprise': (0, 255, 255), # Yellow
    'neutral': (128, 128, 128) # Gray
}

def detect_emotions(frame):
    """Detect emotions in a given image frame."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        emotions_detected = []
        
        for i, (x, y, w, h) in enumerate(faces):
            face_roi = rgb[y:y + h, x:x + w]
            
            # Analyze with DeepFace
            with st.spinner(f'Analyzing face {i+1}...'):
                result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                
            if isinstance(result, list):
                result = result[0]
                
            emotion = result['dominant_emotion']
            emotions_detected.append({
                'Face': i+1,
                'Dominant Emotion': emotion.title(),
                'Confidence': f"{result['emotion'][emotion]:.2f}%"
            })
            
            # Get color for emotion
            color = emotion_colors.get(emotion.lower(), (0, 0, 255))
            
            # Draw on frame (convert back to BGR for display)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{emotion} ({result['emotion'][emotion]:.1f}%)", 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame, emotions_detected, result['emotion'] if faces.size > 0 else None
        
    except Exception as e:
        st.error(f"Error during emotion detection: {str(e)}")
        return frame, [], None

# Sidebar options
option = st.sidebar.radio("Choose Input Method", ["Upload Image", "Use Webcam"])

# ========== Upload Image ==========
if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Convert uploaded file to image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(frame, channels="BGR", use_column_width=True)
        
        with col2:
            st.subheader("Emotion Detection Results")
            # Process & detect emotions
            result_frame, emotions_detected, emotion_scores = detect_emotions(frame.copy())
            st.image(result_frame, channels="BGR", use_column_width=True)
        
        # Display results
        if emotions_detected:
            st.subheader("📊 Detection Summary")
            df = pd.DataFrame(emotions_detected)
            st.dataframe(df, use_container_width=True)
            
            if emotion_scores:
                st.subheader("📈 Emotion Scores")
                emotion_df = pd.DataFrame([emotion_scores]).T
                emotion_df.columns = ['Confidence (%)']
                emotion_df = emotion_df.sort_values('Confidence (%)', ascending=False)
                st.bar_chart(emotion_df)
        else:
            st.warning("No faces detected in the image. Please try another image with clear faces.")

# ========== Webcam ==========
elif option == "Use Webcam":
    st.write("📸 Click below to capture a photo from your webcam:")
    
    # Streamlit built-in webcam capture
    picture = st.camera_input("Take a photo")
    
    if picture:
        # Convert photo to OpenCV image
        file_bytes = np.asarray(bytearray(picture.getbuffer()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Captured Photo")
            st.image(frame, channels="BGR", use_column_width=True)
        
        with col2:
            st.subheader("Emotion Detection Results")
            # Process & detect emotions
            result_frame, emotions_detected, emotion_scores = detect_emotions(frame.copy())
            st.image(result_frame, channels="BGR", use_column_width=True)
        
        # Display results
        if emotions_detected:
            st.subheader("📊 Detection Summary")
            df = pd.DataFrame(emotions_detected)
            st.dataframe(df, use_container_width=True)
            
            if emotion_scores:
                st.subheader("📈 Emotion Scores")
                emotion_df = pd.DataFrame([emotion_scores]).T
                emotion_df.columns = ['Confidence (%)']
                emotion_df = emotion_df.sort_values('Confidence (%)', ascending=False)
                st.bar_chart(emotion_df)
        else:
            st.warning("No faces detected in the photo. Please try taking another photo.")

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.info("""
**About this app:**
- Uses DeepFace for emotion detection
- Supports 7 emotions: Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral
- Upload images or use your webcam
- Real-time face detection with Haar Cascades
""")

st.sidebar.markdown("---")
st.sidebar.warning("""
**Note:** 
The webcam feature captures still photos, not live video, due to Streamlit Cloud limitations.
""")