# Plant Disease Classification with Vision Transformer (ViT)

This project performs plant leaf disease classification using the **Vision Transformer (ViT-B/16)** model. The entire training, evaluation, and explainability workflow is implemented in a single notebook: `plant_disase_classification.ipynb`.

## Project Overview

* **Model:** `ViT-B/16` (`vit_base_patch16_224`)
* **Pretraining:** ImageNet (via `timm`)
* **Dataset:** Kaggle `emmarex/plantdisease` (PlantVillage dataset)
* **Number of Classes:** `15`
* **Total Images:** `20,639`
* **Data Split:** Train `64%` / Validation `16%` / Test `20%`
* **Test Samples After Corrupted File Filtering:** `4,127`

## Repository Contents

This repository includes:

* **plant_disase_classification.ipynb**
  End-to-end pipeline including training, evaluation, and XAI analysis

* **outputs/**
  Pre-generated evaluation metrics and visualizations

* **plant_disease_vit_report.docx**
  Detailed project report

## Project Structure

```
.
├── plant_disase_classification.ipynb
├── plant_disease_vit_report.docx
├── outputs
│   ├── 0.png
│   ├── 1.png
│   ├── 2.png
│   ├── 3.png
│   ├── vit_training_history.png
│   ├── confusion_matrix.png
│   ├── confusion_matrix_normalized.png
│   ├── roc_curves.png
│   ├── pr_curves.png
│   ├── class_metrics_bar.png
│   ├── metrics.csv
│   └── classification_report.csv
└── README.md
```

## Technologies Used

* **Python 3**
* **PyTorch**, **Torchvision**, **Torchmetrics**
* **timm** (Vision Transformer implementation)
* **Albumentations**, **OpenCV**, **Pillow**
* **NumPy**, **Pandas**, **Scikit-learn**
* **Matplotlib**, **Seaborn**
* **tqdm**
* **kagglehub**

## Dataset and Classes

The dataset includes the following **15 classes**:

1. Pepper__bell___Bacterial_spot
2. Pepper__bell___healthy
3. Potato___Early_blight
4. Potato___Late_blight
5. Potato___healthy
6. Tomato_Bacterial_spot
7. Tomato_Early_blight
8. Tomato_Late_blight
9. Tomato_Leaf_Mold
10. Tomato_Septoria_leaf_spot
11. Tomato_Spider_mites_Two_spotted_spider_mite
12. Tomato__Target_Spot
13. Tomato__Tomato_YellowLeaf__Curl_Virus
14. Tomato__Tomato_mosaic_virus
15. Tomato_healthy

## Data Preparation and Augmentation

The notebook includes the following preprocessing steps:

* Label encoding using **LabelEncoder**
* **Stratified train/test split** (`random_state=42`)
* **Albumentations-based augmentations** for training:

  * Resize `224×224`
  * Horizontal & vertical flip
  * RandomRotate90
  * ShiftScaleRotate
  * RandomBrightnessContrast
  * CLAHE
  * ElasticTransform
  * GridDistortion
  * Gaussian Noise

For **validation and test sets**, only resize and normalization are applied.

## Model and Training Configuration

* **Model:**
  `timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=15)`

* **Loss Function:**
  `CrossEntropyLoss` with **class weights** (`compute_class_weight`)

* **Optimizer:**
  `AdamW(lr=1e-4, weight_decay=0.05)`

* **Learning Rate Scheduler:**
  `CosineAnnealingWarmRestarts(T_0=10, T_mult=2, eta_min=1e-6)`

* **Batch Size:** `32`

* **Epochs:** `100`
  Early stopping with `patience=15`

* **Gradient Clipping:** `1.0`

* **Mixed Precision Training:**
  `torch.cuda.amp (AMP)`

## Test Results

Results from `outputs/metrics.csv`:

| Metric                | Value  |
| --------------------- | ------ |
| Test Loss             | 0.0484 |
| Accuracy              | 0.9859 |
| Balanced Accuracy     | 0.9865 |
| Precision (Macro)     | 0.9872 |
| Recall (Macro)        | 0.9865 |
| F1-Score (Macro)      | 0.9868 |
| Precision (Weighted)  | 0.9862 |
| Recall (Weighted)     | 0.9859 |
| F1-Score (Weighted)   | 0.9860 |
| Cohen Kappa           | 0.9846 |
| Matthews Corr Coef    | 0.9847 |
| Jaccard Score (Macro) | 0.9741 |
| Hamming Loss          | 0.0141 |
| Zero-One Loss         | 0.0141 |
| ROC AUC (Macro)       | 0.9999 |
| PR AUC (Macro)        | 0.9988 |

According to `classification_report.csv`, even the lowest-performing classes maintain strong performance:

* **Tomato_Early_blight:** `0.9543`
* **Tomato_Bacterial_spot:** `0.9781`
* **Pepper__bell___Bacterial_spot:** `0.9802`

## Visualizations

### Training History

```
outputs/vit_training_history.png
```

### Confusion Matrix

```
outputs/confusion_matrix.png
outputs/confusion_matrix_normalized.png
```

### ROC and PR Curves

```
outputs/roc_curves.png
outputs/pr_curves.png
```

### Class-wise Metrics

```
outputs/class_metrics_bar.png
```

### Explainable AI (XAI)

Transformer attention analysis is implemented in the notebook, including:

* Attention rollout
* Layer-wise attention visualization
* Attribution-based explanations

Example outputs:

```
outputs/0.png
outputs/1.png
outputs/2.png
outputs/3.png
```

## Running the Notebook

### 1. Environment Setup (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip

pip install torch torchvision torchaudio
pip install timm torchmetrics albumentations opencv-python pillow
pip install numpy pandas scikit-learn matplotlib seaborn tqdm
pip install kagglehub jupyter
```

### 2. Start Notebook

```bash
jupyter notebook plant_disase_classification.ipynb
```

### 3. Execution Notes

* The notebook assumes a Kaggle-style dataset path:

```
/kaggle/input/plantdisease/PlantVillage
```

* For local execution, update the **`base_path` variable** to match your dataset directory.

* **GPU is recommended** for training.

## Outputs and Logs

Evaluation outputs are automatically saved to:

```
results/vit_evaluation
```

In this repository, example outputs are stored in the **outputs/** directory:

* `metrics.csv`
* `classification_report.csv`
* training history
* confusion matrices
* ROC/PR curves

## Strengths

* High classification accuracy
* Robust macro-level metrics
* Class imbalance handling via **class weights**
* Comprehensive evaluation metrics (MCC, Kappa, ROC-AUC, PR-AUC)
* Transformer-based **explainability (XAI)** experiments

## Limitations

* The workflow is **notebook-centric**; production use would benefit from modular scripts
* Dataset paths are **Kaggle-specific**
* Model weights (`.pth`) are not included in the repository

