# Pretrained model artifacts

## Primary H5 model

- File: `model.h5`
- Source: https://github.com/gopiashokan/Potato-Disease-Classification-using-Deep-Learning
- Source license: MIT; the source `LICENSE.md` is included in this repository as `models/UPSTREAM-MODEL-LICENSE.md`.
- Expected classes, in output order:
  1. `Potato___Early_blight`
  2. `Potato___Late_blight`
  3. `Potato___healthy`
- Expected input: RGB image, 256 × 256, pixel values 0–255. The app reads the model input shape and resizes accordingly.
- Source inference example uses RGB pixel arrays without extra normalization.

The app prefers `models/model.h5`. It falls back to `models/potato_disease.keras`, a separate MIT-licensed three-class model, if the H5 file is unavailable.

The upstream accuracy claim has not been independently reproduced in this project. Validate on locally collected farm images before real-world use.
