# Potato Leaf Disease Detection Model

A Streamlit + TensorFlow project that classifies potato leaf photos into:
1. Potato early blight
2. Potato late blight
3. Healthy potato leaf

The interface supports English and Kinyarwanda.

## Models

The app loads the three-class disease model in this order:

- `models/model.h5` (MIT-licensed pretrained H5; class order is Early Blight, Late Blight, Healthy)
- `models/potato_disease.keras` (alternative pretrained Keras model or project-trained model)

It optionally loads `models/leaf_binary.keras` to reject images that are not potato leaves. The training script also exports `leaf_binary.h5`.

Pretrained weights are now included with their upstream MIT license attribution. See `models/README.md` and `models/UPSTREAM-MODEL-LICENSE.md` for source, class order, input expectations, and evaluation caveats.

## Dataset

Use the potato subset of the PlantVillage dataset. A public dataset source and class descriptions are available at:

- Kaggle PlantVillage dataset: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- Dataset paper: Mohanty et al. (2016), https://doi.org/10.3389/fpls.2016.01419
- A CC BY 4.0 potato dataset layout reference: https://github.com/ai-agriculture-circuits-and-systems/Plant_Village_Potato

Prepare the folders as follows (folder names and spelling matter):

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

Put only potato-leaf photos in the three disease folders. For the optional leaf check, put a balanced collection of potato leaves and non-leaf images in the two binary folders. Keep a separate, untouched test set for final evaluation; the included script uses a training/validation split and does not claim a held-out test score.

## Train the models

Python 3.10 or 3.11 is recommended.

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
models/leaf_binary.h5
models/potato_disease.keras
models/model.h5
```

The disease class order is fixed as Early Blight, Late Blight, Healthy. Both models include their own input rescaling, so pass RGB pixel values in the 0-255 range to the app. Do not add a second external normalization step.

## Run locally

```bash
streamlit run app.py
```

Choose English or Kinyarwanda, upload a JPG, PNG, or WEBP image, and select **Analyze photo**.

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/.
2. Sign in with GitHub and select **Create app**.
3. Choose `gumballdavid410-a11y/Potato-leaf-detection-model`.
4. Select branch `main` and main file `app.py`.
5. Deploy and share the generated app URL.

The model files must be available to the deployed app. For large model files, use Git LFS or a trusted model-artifact host and update the loading code accordingly.

## Limitations

This is an educational screening project, not a professionally validated diagnostic tool. PlantVillage images are often cleaner and more controlled than real farm photos. Performance may fall with different cultivars, lighting, camera quality, backgrounds, mixed infections, or early symptoms. Evaluate on independently collected local field images before operational use. A confidence score is not proof that a prediction is correct; consult an agricultural extension officer before making crop-treatment decisions.
