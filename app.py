import streamlit as st
import numpy as np
from deepface import DeepFace
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(page_title="Emotion Recognition", layout="centered")

st.title("🎭 Real-Time Emotion Recognition")
st.write("Detect emotions from an uploaded image or capture from your webcam.")

@st.cache_resource
def initialize_deepface():
    """Initialize DeepFace models"""
    try:
        dummy_img = np.ones((48, 48, 3), dtype=np.uint8) * 128
        DeepFace.analyze(dummy_img, actions=['emotion'], enforce_detection=False)
        return True
    except Exception as e:
        st.error(f"Model initialization error: {e}")
        return False

# Initialize models
with st.spinner("🔄 Loading emotion detection models... (This may take a moment on first run)"):
    model_ready = initialize_deepface()

emotion_colors = {
    'angry': '#FF0000',
    'disgust': '#008000', 
    'fear': '#800080',
    'happy': '#00FF00',
    'sad': '#0000FF',
    'surprise': '#FFFF00',
    'neutral': '#808080'
}

def detect_emotions(image):
    """Detect emotions using DeepFace"""
    if not model_ready:
        return image, [], None
        
    try:
        img_array = np.array(image)
        results = DeepFace.analyze(img_array, actions=['emotion'], enforce_detection=False)
        
        if not isinstance(results, list):
            results = [results]
        
        emotions_detected = []
        draw = ImageDraw.Draw(image)
        
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        for i, result in enumerate(results):
            emotion = result['dominant_emotion']
            confidence = result['emotion'][emotion]
            
            emotions_detected.append({
                'Face': i+1,
                'Emotion': emotion.title(),
                'Confidence': f"{confidence:.1f}%"
            })
            
            if 'region' in result and result['region']:
                region = result['region']
                x, y, w, h = region['x'], region['y'], region['w'], region['h']
                color = emotion_colors.get(emotion.lower(), '#FF0000')
                
                draw.rectangle([x, y, x+w, y+h], outline=color, width=3)
                text = f"{emotion} ({confidence:.1f}%)"
                draw.text((x, y-25), text, fill=color, font=font)
        
        return image, emotions_detected, results[0]['emotion'] if results else None
        
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        return image, [], None

# Main interface
tab1, tab2 = st.tabs(["📁 Upload Image", "📸 Use Webcam"])

with tab1:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(image, use_column_width=True)
        
        with col2:
            st.subheader("Results")
            with st.spinner("🔍 Analyzing emotions..."):
                result_image, emotions, scores = detect_emotions(image.copy())
            st.image(result_image, use_column_width=True)
        
        if emotions:
            st.subheader("📊 Detection Results")
            df = pd.DataFrame(emotions)
            st.dataframe(df, use_container_width=True)
            
            if scores:
                st.subheader("📈 Emotion Breakdown")
                chart_data = pd.DataFrame([scores]).T.sort_values(0, ascending=False)
                st.bar_chart(chart_data)

with tab2:
    st.write("📸 Capture a photo using your camera:")
    camera_photo = st.camera_input("Take a picture")
    
    if camera_photo:
        image = Image.open(camera_photo).convert('RGB')
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Captured")
            st.image(image, use_column_width=True)
        
        with col2:
            st.subheader("Results")
            with st.spinner("🔍 Analyzing emotions..."):
                result_image, emotions, scores = detect_emotions(image.copy())
            st.image(result_image, use_column_width=True)
        
        if emotions:
            st.subheader("📊 Detection Results")
            df = pd.DataFrame(emotions)
            st.dataframe(df, use_container_width=True)

# Sidebar
st.sidebar.markdown("### 🎭 About")
st.sidebar.info("""
This app detects emotions in faces using AI:
- **7 emotions**: Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral
- **Upload images** or **use webcam**
- **Powered by**: DeepFace & TensorFlow
""")

if not model_ready:
    st.sidebar.error("⚠️ Models not loaded properly. Please refresh the page.")
else:
    st.sidebar.success("✅ Ready for emotion detection!")