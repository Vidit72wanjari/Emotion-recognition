import streamlit as st
import numpy as np
from PIL import Image

st.title("🎭 Emotion Recognition Test")
st.write("Testing basic functionality...")

# Test basic functionality
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.success("✅ Image upload works!")
    
    # Try importing DeepFace only when needed
    try:
        with st.spinner("Loading DeepFace..."):
            from deepface import DeepFace
        st.success("✅ DeepFace imported successfully!")
        
        # Try a simple analysis
        try:
            img_array = np.array(image)
            with st.spinner("Analyzing emotions..."):
                result = DeepFace.analyze(img_array, actions=['emotion'], enforce_detection=False)
            
            if isinstance(result, list):
                result = result[0]
            
            st.success("✅ Emotion analysis works!")
            st.json(result['emotion'])
            
        except Exception as e:
            st.error(f"❌ Emotion analysis failed: {e}")
            
    except Exception as e:
        st.error(f"❌ DeepFace import failed: {e}")

st.sidebar.info("This is a test version to check what works and what doesn't.")