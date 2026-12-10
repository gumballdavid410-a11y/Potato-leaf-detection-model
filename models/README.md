# Model artifact setup

The application uses a three-class potato leaf model with outputs in this order:

1. Potato___Early_blight
2. Potato___Late_blight
3. Potato___healthy

## Download the compatible pretrained artifact

The source model is maintained in the MIT-licensed repository:
https://github.com/Princeg1204/potato-disease-classification-cnn

Download `models/best_model.keras` from that repository and place it here as:

`models/potato_disease.keras`

The matching class map is in `models/class_names.json` in that source repository. Copy it here unchanged.

This repository's inference app loads `models/potato_disease.keras` first and falls back to `models/model.h5`.

The upstream model README documents 256x256 RGB inputs. Verify the upstream model's input shape and preprocessing before production use. Its stated 98.28% test accuracy is an upstream-reported result and has not been independently reproduced in this project.

## Train from local data instead

Use `python train.py --data data` as documented in the root README to create both the Keras and H5 export formats. Keep separate held-out field images for a realistic evaluation.
