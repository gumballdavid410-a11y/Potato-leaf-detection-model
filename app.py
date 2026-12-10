import os
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Potato Leaf Doctor", page_icon="🌿", layout="centered")

TEXT = {
    "English": {
        "title": "Potato Leaf Disease Detector",
        "intro": "Upload a clear photo of one potato leaf. The app screens for early blight, late blight, or a healthy leaf.",
        "upload": "Upload a leaf photo",
        "run": "Analyze photo",
        "notleaf": "This image does not appear to be a potato leaf. Please upload a clear photo of a potato leaf.",
        "healthy": "Healthy potato leaf",
        "early": "Potato early blight detected",
        "late": "Potato late blight detected",
        "unknown": "The model is not confident enough to make a prediction. Try a clearer, well-lit photo showing one leaf.",
        "confidence": "Confidence",
        "warning": "This is an AI screening result, not a confirmed diagnosis. Consult an agricultural extension officer before deciding on treatment.",
        "missing": "No disease model found. Add models/potato_disease.keras or models/model.h5. See README.md for instructions.",
        "details": "Prediction details",
        "leaf": "Leaf check",
        "yes": "Potato leaf",
        "no": "Not a potato leaf",
        "choose": "Choose a JPG, PNG, or WEBP image to begin.",
        "no_gate": "The separate potato-leaf validation model is not installed. This result is only reliable for potato-leaf photos; non-potato images may be misclassified.",
    },
    "Kinyarwanda": {
        "title": "Isuzuma ry'indwara z'ibibabi by'ibirayi",
        "intro": "Ohereza ifoto isobanutse y'ikibabi kimwe cy'ikirayi. Porogaramu ishakisha early blight, late blight cyangwa ikibabi kizima.",
        "upload": "Ohereza ifoto y'ikibabi",
        "run": "Suzuma ifoto",
        "notleaf": "Iyi foto isa n'itari ikibabi cy'ikirayi. Ohereza ifoto isobanutse y'ikibabi cy'ikirayi.",
        "healthy": "Ikibabi cy'ikirayi kizima",
        "early": "Hagaragaye indwara ya early blight",
        "late": "Hagaragaye indwara ya late blight",
        "unknown": "Porogaramu ntiyizeye neza igisubizo. Gerageza ifoto isobanutse, ifite urumuri ruhagije kandi igaragaza ikibabi kimwe.",
        "confidence": "Urwego rw'icyizere",
        "warning": "Iki ni igisubizo cy'ubwenge buhangano gusa, si isuzuma ryemejwe. Baza umukozi ushinzwe ubujyanama mu buhinzi mbere yo gufata icyemezo cyo gukoresha umuti.",
        "missing": "Model y'indwara ntibonetse. Shyira models/potato_disease.keras cyangwa models/model.h5. Reba amabwiriza muri README.md.",
        "details": "Ibisobanuro by'isuzuma",
        "leaf": "Kugenzura ikibabi",
        "yes": "Ni ikibabi cy'ikirayi",
        "no": "Si ikibabi cy'ikirayi",
        "choose": "Hitamo ifoto ya JPG, PNG cyangwa WEBP kugira ngo utangire.",
        "no_gate": "Model itandukanye igenzura niba ari ikibabi cy'ikirayi ntirashyizwemo. Igisubizo cyizewe gusa ku mafoto y'ibibabi by'ibirayi; andi mafoto ashobora gushyirwa mu byiciro bitari byo.",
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

    # The project-trained model is preferred. The H5 filename is supported
    # for the compatible three-class potato model described in README.md.
    disease_path = next(
        (path for path in ("models/potato_disease.keras", "models/model.h5")
         if os.path.exists(path)),
        None,
    )
    if disease_path is None:
        return None, None, None

    disease_model = tf.keras.models.load_model(disease_path, compile=False)
    leaf_path = "models/leaf_binary.keras"
    leaf_model = (
        tf.keras.models.load_model(leaf_path, compile=False)
        if os.path.exists(leaf_path)
        else None
    )
    input_shape = disease_model.input_shape
    image_height = int(input_shape[1]) if input_shape[1] else 255
    image_width = int(input_shape[2]) if input_shape[2] else 255
    return leaf_model, disease_model, (image_height, image_width)


if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button(t["run"], type="primary"):
            try:
                leaf_model, disease_model, image_size = load_models()
            except Exception as error:
                st.error(f"Could not load the trained model: {error}")
                st.stop()

            if disease_model is None:
                st.error(t["missing"])
            else:
                def make_batch(model):
                    shape = model.input_shape
                    height = int(shape[1]) if shape[1] else image_size[0]
                    width = int(shape[2]) if shape[2] else image_size[1]
                    pixels = np.asarray(
                        image.resize((width, height)),
                        dtype=np.float32,
                    )
                    return np.expand_dims(pixels, axis=0)

                batch = make_batch(disease_model)
                st.subheader(t["details"])

                if leaf_model is not None:
                    leaf_batch = make_batch(leaf_model)
                    leaf_probability = float(leaf_model.predict(leaf_batch, verbose=0)[0][0])
                    if leaf_probability < 0.5:
                        st.error(t["notleaf"])
                        st.caption(
                            f'{t["leaf"]}: {t["no"]} ({(1 - leaf_probability) * 100:.1f}%)'
                        )
                        st.info(t["warning"])
                        st.stop()
                    st.caption(
                        f'{t["leaf"]}: {t["yes"]} ({leaf_probability * 100:.1f}%)'
                    )
                else:
                    st.warning(t["no_gate"])

                probabilities = disease_model.predict(batch, verbose=0)[0]
                labels = ["Potato_Early_Blight", "Potato_Late_Blight", "Potato_Healthy"]
                if len(probabilities) != 3:
                    st.error(
                        "The loaded model does not have three output classes. "
                        "Use a model trained for Early Blight, Late Blight, and Healthy potato leaves."
                    )
                else:
                    index = int(np.argmax(probabilities))
                    confidence = float(probabilities[index])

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
