# Potato Leaf Disease Detection Model

A Streamlit + TensorFlow project that screens uploaded images for potato leaves and classifies potato leaves into:

1. Potato early blight
2. Potato late blight
3. Healthy potato leaf

The interface supports **English and Kinyarwanda**. If the uploaded image is not recognized as a potato leaf, the app asks the user to upload a clear potato-leaf photo.

## Important: train the models before using the detector

This repository contains the application and training code, but **does not contain trained model weights yet**. The app will display a setup message until both model files have been trained and added:

- `models/leaf_binary.keras` — distinguishes potato leaves from non-leaf images.
- `models/potato_disease.keras` — classifies early blight, late blight, and healthy potato leaves.

A model cannot make meaningful predictions until it has been trained with correctly labelled images.

## 1. Prepare the image dataset

**Easiest route: Google Colab.** Open [`notebooks/Train_Potato_Leaf_Doctor.ipynb`](notebooks/Train_Potato_Leaf_Doctor.ipynb) in GitHub, choose **Open in Colab**, then run the cells from top to bottom. It downloads the PlantVillage dataset through TensorFlow Datasets, builds the folder structure, adds non-leaf examples from CIFAR-10, trains both models, and downloads a `trained_models.zip` file. The notebook needs a Colab runtime and may take a while; choose a GPU runtime when available. The notebook's generated dataset is a starter training set, not a substitute for field validation.

Dataset reference: [PlantVillage dataset in TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/plant_village) and [original PlantVillage project](https://github.com/spMohanty/PlantVillage-Dataset).


Create this folder structure on your computer:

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

- Put photos of objects that are **not leaves** in `leaf_binary/non_leaf` (people, animals, buildings, food, vehicles, other objects, etc.).
- Put varied potato-leaf photos in `leaf_binary/potato_leaf`.
- Put correctly labelled potato-leaf images in the three `potato_disease` folders.
- Use diverse images, backgrounds, lighting, camera angles, and potato varieties. Avoid duplicates and incorrect labels.
- Keep an independent test set aside; do not use it during training.

The PlantVillage potato subset can be a starting point for the three potato conditions. Obtain it from a legitimate source and follow its licence. You must also prepare a separate, varied non-leaf dataset for the image rejection model.

## 2. Install dependencies and train

Python 3.10 or 3.11 is recommended. TensorFlow installation depends on your operating system.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install and train:

```bash
pip install -r requirements.txt
python train.py --data data
```

The training script uses MobileNetV2 with ImageNet weights; an internet connection is needed the first time those weights are downloaded. Training time depends on the computer and dataset.

When training finishes, confirm that both files exist:

```text
models/leaf_binary.keras
models/potato_disease.keras
```

Extract `trained_models.zip` and copy both `.keras` files into the repository's `models/` folder, then push them to GitHub. If a model file exceeds GitHub's normal file-size limit, use Git LFS or a trusted model-artifact host and update the app to load it from there.

## 3. Run the application locally

From the project folder:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal. Select English or Kinyarwanda, upload a clear JPG, PNG, or WEBP photo, and click the analyze button.

## 4. Deploy so your teacher can access it

After the trained model files have been added to this public GitHub repository:

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with GitHub.
3. Select **Create app**.
4. Choose this repository: `gumballdavid410-a11y/Potato-leaf-detection-model`.
5. Select the `main` branch and set the main file path to `app.py`.
6. Click **Deploy**.
7. Share the generated public Streamlit app URL with your teacher.

The public GitHub repository shows the source code. The deployed Streamlit URL lets your teacher run the app in a browser.

## Project files

- `app.py` — Streamlit user interface and prediction flow.
- `train.py` — trains the two image-classification models.
- `requirements.txt` — Python dependencies.
- `models/` — location for trained model files.

## Limitations and responsible use

This is an educational starter project, not a professionally validated plant-disease diagnostic tool. Accuracy depends on dataset quality and independent testing. Models may fail on unfamiliar varieties, poor lighting, cluttered backgrounds, mixed infections, pests, or nutrient deficiencies. A confidence score is not proof that a prediction is correct. Consult an agricultural extension officer before making crop-treatment decisions.
