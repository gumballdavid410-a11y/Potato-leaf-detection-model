import os
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Potato Leaf Doctor", page_icon="🌿", layout="centered")

TEXT = {
    "English": {
        "title": "Potato Leaf Disease Detector",
        "intro": "Upload a clear photo of one potato leaf. The app checks whether the image is a potato leaf, then screens for early blight, late blight, or a healthy leaf.",
        "upload": "Upload a leaf photo",
        "run": "Analyze photo",
        "notleaf": "This image does not appear to be a potato leaf. Please upload a clear photo of a potato leaf.",
        "healthy": "Healthy potato leaf",
        "early": "Potato early blight detected",
        "late": "Potato late blight detected",
        "unknown": "The model is not confident enough to make a prediction. Try a clearer, well-lit photo showing one leaf.",
        "confidence": "Confidence",
        "warning": "This is an AI screening result, not a confirmed diagnosis. Consult an agricultural extension officer before deciding on treatment.",
        "missing": "Trained model files are missing. Follow the training instructions in README.md, then add the generated model files to the models/ folder.",
        "details": "Prediction details",
        "leaf": "Leaf check",
        "yes": "Potato leaf",
        "no": "Not a potato leaf",
        "choose": "Choose a JPG, PNG, or WEBP image to begin.",
    },
    "Kinyarwanda": {
        "title": "Isuzuma ry'indwara z'ibibabi by'ibirayi",
        "intro": "Ohereza ifoto isobanutse y'ikibabi kimwe cy'ikirayi. Porogaramu ibanza kugenzura niba ari ikibabi cy'ikirayi, hanyuma igashakisha early blight, late blight cyangwa ikibabi kizima.",
        "upload": "Ohereza ifoto y'ikibabi",
        "run": "Suzuma ifoto",
        "notleaf": "Iyi foto isa n'itari ikibabi cy'ikirayi. Ohereza ifoto isobanutse y'ikibabi cy'ikirayi.",
        "healthy": "Ikibabi cy'ikirayi kizima",
        "early": "Hagaragaye indwara ya early blight",
        "late": "Hagaragaye indwara ya late blight",
        "unknown": "Porogaramu ntiyizeye neza igisubizo. Gerageza ifoto isobanutse, ifite urumuri ruhagije kandi igaragaza ikibabi kimwe.",
        "confidence": "Urwego rw'icyizere",
        "warning": "Iki ni igisubizo cy'ubwenge buhangano gusa, si isuzuma ryemejwe. Baza umukozi ushinzwe ubujyanama mu buhinzi mbere yo gufata icyemezo cyo gukoresha umuti.",
        "missing": "Amadosiye ya model yatojwe ntaboneka. Kurikiza amabwiriza yo kuyitoza ari muri README.md, hanyuma ushyire amadosiye yakozwe muri models/.",
        "details": "Ibisobanuro by'isuzuma",
        "leaf": "Kugenzura ikibabi",
        "yes": "Ni ikibabi cy'ikirayi",
        "no": "Si ikibabi cy'ikirayi",
        "choose": "Hitamo ifoto ya JPG, PNG cyangwa WEBP kugira ngo utangire.",
    },
}

st.title("🌿 Potato Leaf Doctor")
language = st.selectbox("Language / Ururimi", list(TEXT.keys()))
t = TEXT[language]
st.header(t["title"])
st.write(t["intro"])
uploaded = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png", "webp"])

@st.cache_resource
def load_models():
    import tensorflow as tf
    leaf_path = "models/leaf_binary.keras"
    disease_path = "models/potato_disease.keras"
    if not (os.path.exists(leaf_path) and os.path.exists(disease_path)):
        return None
    return (
        tf.keras.models.load_model(leaf_path),
        tf.keras.models.load_model(disease_path),
    )

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button(t["run"], type="primary"):
            models = load_models()
            if models is None:
                st.error(t["missing"])
            else:
                leaf_model, disease_model = models
                # Keep pixels in the 0..255 range; preprocessing is inside each model.
                pixels = np.asarray(image.resize((224, 224)), dtype=np.float32)
                batch = np.expand_dims(pixels, axis=0)
                leaf_probability = float(leaf_model.predict(batch, verbose=0)[0][0])
                st.subheader(t["details"])

                if leaf_probability < 0.5:
                    st.error(t["notleaf"])
                    st.caption(f'{t["leaf"]}: {t["no"]} ({(1 - leaf_probability) * 100:.1f}%)')
                else:
                    probabilities = disease_model.predict(batch, verbose=0)[0]
                    labels = ["Potato_Early_Blight", "Potato_Late_Blight", "Potato_Healthy"]
                    index = int(np.argmax(probabilities))
                    confidence = float(probabilities[index])
                    st.caption(f'{t["leaf"]}: {t["yes"]} ({leaf_probability * 100:.1f}%)')

                    if confidence < 0.60:
                        st.warning(t["unknown"])
                    else:
                        message = [t["early"], t["late"], t["healthy"]][index]
                        if index == 2:
                            st.success("✅ " + message)
                        else:
                            st.warning("⚠️ " + message)
                        st.metric(t["confidence"], f"{confidence * 100:.1f}%")

                    st.write(" | ".join(
                        f"{labels[i]}: {probabilities[i] * 100:.1f}%"
                        for i in range(3)
                    ))
                st.info(t["warning"])
    except Exception as error:
        st.error(f"Could not read this image: {error}")
else:
    st.info(t["choose"])
