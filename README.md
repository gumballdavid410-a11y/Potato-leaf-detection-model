# Potato Leaf Disease Detection Model

A Streamlit + TensorFlow project that classifies potato leaf photos into:
1. Potato early blight
2. Potato late blight
3. Healthy potato leaf

The interface supports English and Kinyarwanda.

## Model files

The app looks for these model files in this order:

- `models/potato_disease.keras` — the three-class model produced by this repository's training script.
- `models/model.h5` — an optional compatible three-class H5 model.
- `models/leaf_binary.keras` — optional second-stage model that checks whether an image is a potato leaf before disease classification.

**Important:** The disease model and the leaf-validation model do different jobs. If `leaf_binary.keras` is missing, the app can still classify potato leaf images, but it cannot reliably reject non-potato images. Upload potato-leaf photos only in that case.

### Optional pretrained H5 model

A public example repository lists a potato-only model with these output classes: Early Blight, Late Blight, and Healthy. Its prediction code uses 255 × 255 RGB images:

[PlantDiseaseDetection-CNN model.h5](https://github.com/VyomThaker-2154/PlantDiseaseDetection-CNN/blob/main/model.h5)

If you have permission to use that model, download the file and place it here:

```text
models/model.h5
```

The upstream repository does not show a clear open-source licence in its project files, so check with its owner before redistributing the weights or presenting them as your own. The app supports the H5 file format, but compatibility should be tested in your TensorFlow environment.

## Train your own models

Python 3.10 or 3.11 is recommended.

Prepare this folder structure:

```text
data/
  leaf_binary/
    non_leaf/
    potato_leaf/
  potato_disease/
    Potato_Early_Blight/
    Potato_Late_Blight/
    Potato_Healthy/
```

Put non-leaf images in `leaf_binary/non_leaf`, potato-leaf images in `leaf_binary/potato_leaf`, and correctly labelled potato images in the three disease folders. Keep an independent test set aside.

Install dependencies and train:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py --data data
```

Training creates:

```text
models/leaf_binary.keras
models/potato_disease.keras
```

## Run locally

```bash
streamlit run app.py
```

Choose English or Kinyarwanda, upload a JPG, PNG, or WEBP image, and select **Analyze photo**.

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with GitHub and select **Create app**.
3. Choose `gumballdavid410-a11y/Potato-leaf-detection-model`.
4. Select branch `main` and main file `app.py`.
5. Deploy and share the generated app URL.

The model files must be available to the deployed app. For large files, use Git LFS or a trusted model-artifact host and update the loading code accordingly.

## Limitations

This is an educational screening project, not a professionally validated diagnostic tool. Accuracy depends on the model, data quality, and independent testing. A confidence score is not proof that a prediction is correct. Consult an agricultural extension officer before making crop-treatment decisions.
