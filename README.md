# Retinal color and texture feature extraction

## Project overview

This minor project demonstrates classical image processing on retinal fundus
images. It extracts a fixed-length vector of **51 color and texture descriptors**
from each image and presents the results in an interactive Streamlit interface.
The project does not train a diagnostic model.

## Features

- Explore the training, validation, and test splits in the `archive` folder.
- Select a dataset image or upload a supported image format for feature extraction.
- Inspect RGB/HSV statistics, normalized RGB histograms, GLCM properties, and an
  LBP histogram.
- Export features for an entire dataset split as a CSV.
- Read the processing methodology and feature definitions in the app.

## Setup

Use Python 3.10 or later. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the frontend

```powershell
streamlit run app.py
```

The app expects the supplied dataset to retain this layout:

```text
archive/
  train_1.csv
  valid.csv
  test.csv
  train_images/train_images/<id_code>.png
  val_images/val_images/<id_code>.png
  test_images/test_images/<id_code>.png
```

## Run feature extraction from the command line

Extract features for the training split:

```powershell
python main.py --image-dir archive/train_images/train_images --manifest archive/train_1.csv --output train_features.csv
```

To process another split, use its matching image directory and manifest, such as
`archive/val_images/val_images` with `archive/valid.csv`.

## Feature definitions

| Family | Descriptors | Count |
|---|---|---:|
| RGB and HSV | Mean and standard deviation for each of six channels | 12 |
| RGB histograms | Eight normalized intensity bins for each RGB channel | 24 |
| GLCM | Contrast, dissimilarity, homogeneity, energy, correlation | 5 |
| LBP | Ten normalized uniform-pattern histogram bins | 10 |
| **Total** | | **51** |

Images are resized proportionally to a maximum side of 512 pixels before
calculation by default. GLCM is calculated with eight grayscale levels, distances
1 and 3, and four orientations. Batch exports include dataset annotations when
they are present in the split manifest.

## Important limitation

This is an educational image-feature extraction demonstration, not a medical
device. Feature values and dataset annotations must not be used to diagnose,
screen, or make treatment decisions.
