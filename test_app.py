import streamlit as st

st.title("🧪 Zero Dependencies Test")
st.write("This app uses only built-in Python and Streamlit libraries.")

# Test basic Streamlit functionality
name = st.text_input("Enter your name:")
if name:
    st.write(f"Hello, {name}! 👋")

# Test file upload with built-in functionality
uploaded_file = st.file_uploader("Upload any file", type=None)
if uploaded_file is not None:
    st.write(f"✅ File uploaded: {uploaded_file.name}")
    st.write(f"File size: {uploaded_file.size} bytes")

# Test basic widgets
slider_val = st.slider("Test slider", 0, 100, 50)
st.write(f"Slider value: {slider_val}")

if st.button("Test Button"):
    st.balloons()
    st.success("✅ All basic functionality works!")

st.sidebar.info("If you see this, your Streamlit Cloud account is working fine!")