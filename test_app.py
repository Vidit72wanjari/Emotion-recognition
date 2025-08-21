import streamlit as st
from PIL import Image

st.title("🎭 Basic Test - No ML Libraries")
st.write("Testing if basic Streamlit deployment works...")

# Test image upload
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="✅ Image upload works!", use_column_width=True)
    st.success("Basic functionality is working!")
    
    # Show image info
    st.write(f"Image size: {image.size}")
    st.write(f"Image mode: {image.mode}")
else:
    st.info("👆 Upload an image to test basic functionality")

# Test webcam
st.write("---")
st.write("📸 Testing webcam capture:")
picture = st.camera_input("Take a photo")

if picture:
    image = Image.open(picture)
    st.image(image, caption="✅ Webcam capture works!")
    st.success("Webcam functionality is working!")

st.sidebar.success("✅ If you see this, Streamlit deployment is working!")
st.sidebar.info("Next step: Add ML libraries one by one")