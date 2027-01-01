import io

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Same order as the `categories` list used in training
CATEGORIES = [
    "WHITE CRESTED HORNBILL", "WHITE EARED HUMMINGBIRD", "WHITE NECKED RAVEN",
    "WHITE TAILED TROPIC", "WILD TURKEY", "WILLOW PTARMIGAN",
    "WILSONS BIRD OF PARADISE", "WOOD DUCK", "WOOD THRUSH",
    "YELLOW BELLIED FLOWERPECKER", "YELLOW BREASTED CHAT",
    "YELLOW HEADED BLACKBIRD", "ZEBRA DOVE",
]


# Load saved model (cached, so it loads only once)
@st.cache_resource
def get_model():
    return load_model("bird_model.keras")


model = get_model()

# App title
st.title("Bird Variety Prediction App")
st.write("Predict the bird variety using a CNN model")

# User input
st.sidebar.header("Bird Image")
uploaded_file = st.sidebar.file_uploader("Upload a bird photo", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Upload a bird photo from the sidebar to get a prediction.")
    st.stop()

st.image(uploaded_file, caption="Uploaded image", width=400)

# Preprocess input (same steps as in training)
img = load_img(io.BytesIO(uploaded_file.getvalue()), target_size=(150, 150))
input_array = np.array([img_to_array(img) / 255])

# Prediction
probabilities = model.predict(input_array)[0]
best = int(np.argmax(probabilities))

# Output
st.subheader("Prediction Result")
st.write(f"🐦 {CATEGORIES[best].title()}")
st.write(f"Model confidence: {probabilities[best]:.1%}")

st.subheader("Top 3 Guesses")
for i in np.argsort(probabilities)[::-1][:3]:
    st.write(f"{CATEGORIES[i].title()}: {probabilities[i]:.1%}")
