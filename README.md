#  CUB-200-2011 Fine-Grained Bird Species Classification

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

A comprehensive deep learning project for fine-grained bird species classification using the CUB-200-2011 dataset. This project implements multiple state-of-the-art architectures, advanced preprocessing pipelines, and provides an interactive web interface for model testing.

![Bird Classification Banner](https://via.placeholder.com/1200x300/2E86AB/FFFFFF?text=CUB-200+Bird+Species+Classification)

##  Table of Contents

- [Features](#-features)
- [Dataset](#-dataset)
- [Models & Results](#-models--results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Preprocessing Pipeline](#-preprocessing-pipeline)
- [Training Strategies](#-training-strategies)
- [Web Interface](#-web-interface)
- [Results](#-results)
- [Contributing](#-contributing)
- [License](#-license)
- [References](#-references)

##  Features

-  **Multiple Model Architectures**: Vision Transformer (ViT), ConvNeXt (Tiny & Base), EfficientNetV2-B0
-  **Advanced Preprocessing**: Bounding box cropping, background removal, data augmentation (3x multiplier)
-  **State-of-the-Art Techniques**: RandAugment, CutMix, Mixup, Progressive Resolution Training
-  **Interactive Web UI**: Streamlit-based interface for testing models with real-time predictions
-  **Comprehensive Evaluation**: Confusion matrices, per-class accuracy, Top-K metrics
-  **Production-Ready**: Optimized models for deployment (7M - 89M parameters)
-  **Detailed Documentation**: Complete project report with training insights

##  Dataset

**CUB-200-2011 (Caltech-UCSD Birds-200-2011)**

- **Total Images**: 11,788
- **Classes**: 200 bird species
- **Train Set**: 5,994 images (→ 17,982 after augmentation)
- **Test Set**: 5,794 images
- **Annotations**: Bounding boxes, segmentation masks, 15 part locations per image

### Data Distribution

```
├── Train (Original): 5,994 images
├── Train (Augmented): 17,982 images (3x multiplier)
└── Validation/Test: 5,794 images
```

##  Models & Results

| Model | Architecture | Parameters | Val Accuracy | Top-5 Acc | Training Time |
|-------|-------------|-----------|--------------|-----------|---------------|
| **ConvNeXt-Base (Optimized)**  | convnext_base | 89M | **~91%** | **~95%** | ~6-7 hours |
| **Vision Transformer** | vit_base_patch16_224 | 86M | **77.0%** | **92%** | ~4-5 hours |
| **ConvNeXt-Tiny** | convnext_tiny | 28M | **76.5%** | **91%** | ~2-3 hours |
| **EfficientNetV2-B0**  | tf_efficientnetv2_b0 | 7M | **76-77%** | **90%** | ~1-2 hours |

### Best Model Configuration

```python
Model: ConvNeXt-Base (Optimized)
- RandAugment (n=2, m=9)
- CutMix (α=1.0) + Mixup (α=0.2)
- Progressive Resolution Training (224→288→384)
- Label Smoothing (0.15)
- Drop Path Rate: 0.3
- Test Time Augmentation (TTA)
```

##  Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- 16GB+ RAM recommended

### Clone Repository

```bash
git clone https://github.com/yourusername/cub-bird-classification.git
cd cub-bird-classification
```

### Create Virtual Environment

```bash
python -m venv env310

env310\Scripts\activate

source env310/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
numpy>=1.24.0
pandas>=2.0.0
opencv-python>=4.7.0
pillow>=10.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
streamlit>=1.28.0
tqdm>=4.65.0
```

### Download Dataset

1. Download CUB-200-2011 from [official source](http://www.vision.caltech.edu/datasets/cub_200_2011/)
2. Extract to `./archive/CUB_200_2011/`
3. Download segmentation masks (optional but recommended)

##  Usage

### 1. Data Preprocessing

Run the complete preprocessing pipeline:

```bash

python preprocessing_pipeline.py


python part_based_preprocessing.py
```

This will create:
-  Step 1: Bounding box cropped images
-  Step 2: Background-removed images (using segmentation masks)
-  Step 3: Augmented and resized images (224×224)

### 2. Model Training

Train different architectures:

```bash

python train_vit.py


python train_convnext.py

python train_convnext_optimized.py


python train_multibranch_augmented.py
```

Each training script implements:
-  Two-phase training (frozen backbone → full fine-tuning)
-  Automatic checkpoint saving
-  Training history visualization
-  Early stopping with patience

### 3. Web Interface

Launch the interactive Streamlit app:

```bash
streamlit run app_test_models.py
```

Then open **http://localhost:8501** in your browser.

**Features:**
-  Select from best trained models
-  Upload bird images for classification
-  View Top-5 predictions with confidence scores
-  Compare model performances
-  Filter models by type and architecture

### 4. Model Comparison

Compare multiple models programmatically:

```bash
python compare_models.py
```

Generates:
- Confusion matrices
- Per-class accuracy charts
- Top-K accuracy comparisons
- Statistical summaries

##  Project Structure

```
DeepLearning/
│
├──  README.md                          # This file
├──  PROJE_RAPORU.md                    # Detailed project report (Turkish)
├──  requirements.txt                   # Python dependencies
│
├──  Preprocessing Scripts
│   ├── preprocessing_pipeline.py         # Main 3-step pipeline
│   ├── part_based_preprocessing.py       # Multi-stream preprocessing
│   ├── run_step2.py                      # Background removal only
│   └── run_step3.py                      # Augmentation only
│
├──  Training Scripts
│   ├── train_vit.py                      # Vision Transformer
│   ├── train_convnext.py                 # ConvNeXt-Tiny
│   ├── train_convnext_optimized.py       # ConvNeXt-Base (Advanced)
│   ├── train_multibranch_augmented.py    # EfficientNetV2-B0
│   └── train_single_efficientnet.py      # Single-branch variant
│
├──  Interface & Evaluation
│   ├── app_test_models.py                # Streamlit web interface
│   ├── test_models_interactive.py        # CLI testing tool
│   └── compare_models.py                 # Model comparison tool
│
├──  archive/                           # Data directory
│   ├── CUB_200_2011/                     # Raw dataset
│   ├── preprocessing_steps/              # Preprocessed data
│   │   ├── step1_bbox_cropped/
│   │   ├── step2_background_removed/
│   │   └── step3_augmented/
│   │       ├── train/                    # 17,982 images
│   │       └── val/                      # 5,794 images
│   ├── fala_preprocessing/               # Part-based outputs
│   └── segmentations/                    # Segmentation masks
│
└──  models/                            # Trained models
    ├── best_model_phase2_*.pth           # ViT models
    ├── convnext/                         # ConvNeXt models
    ├── convnext_optimized/               # Optimized ConvNeXt
    ├── multibranch/                      # EfficientNet models
    └── training_history.json             # Training logs
```

##  Preprocessing Pipeline

### Step 1: Bounding Box Cropping
```python
Input:  Original images (variable size)
Method: CUB-200-2011 bounding box annotations
Output: Cropped images (focus on bird)
Stats:  ~35-45% area retained, removes background noise
```

### Step 2: Background Removal
```python
Input:  Cropped images
Method: Segmentation masks + binary threshold
Output: Bird-only images (black/white background)
Stats:  ~40-50% foreground ratio, cleaner features
```

### Step 3: Augmentation & Resize
```python
Input:  Background-removed images
Method: 
  - RandomResizedCrop(224, scale=(0.8, 1.0))
  - RandomHorizontalFlip(p=0.5)
  - ColorJitter (brightness, contrast, saturation, hue)
  - Normalize (ImageNet statistics)
Output: 224×224 augmented images
Stats:  5,994 → 17,982 train images (3x multiplier)
```

### Advanced Techniques (ConvNeXt Optimized)
```python
- RandAugment(n=2, m=9): Random augmentation combinations
- CutMix(α=1.0): Mix two images with random patches
- Mixup(α=0.2): Pixel-level image blending
- Progressive Training: 224→288→384 resolution stages
```

##  Training Strategies

### Two-Phase Training

**Phase 1: Warm-up (Frozen Backbone)**
```python
Epochs: 10-15
Learning Rate: 1e-3
Optimizer: AdamW (weight_decay=0.01)
Scheduler: CosineAnnealingLR
Loss: CrossEntropyLoss
Goal: Train classification head
```

**Phase 2: Fine-Tuning (Full Model)**
```python
Epochs: 30-50
Learning Rate: 5e-6 (very small)
Optimizer: AdamW
Scheduler: CosineAnnealingLR
Loss: CrossEntropyLoss + Label Smoothing (0.1-0.15)
Early Stopping: Patience=10-15
Goal: Fine-tune all layers
```

### Regularization Techniques
-  Dropout (0.2-0.3)
-  Label Smoothing (0.1-0.15)
-  Weight Decay (0.01)
-  Drop Path / Stochastic Depth (0.3)
-  Early Stopping

##  Web Interface

The Streamlit app provides:

### Model Selection
-  Filter by model type (ViT, ConvNeXt, EfficientNet)
-  View validation accuracy for each model
-  Select best performing models

### Image Classification
-  Upload bird images (JPG, PNG)
-  Real-time prediction
-  Top-5 predictions with confidence scores
-  Visual probability distributions

### Performance Comparison
-  Model comparison table
-  Performance metrics dashboard
-  Best model highlighting

**Screenshot Example:**
```
┌─────────────────────────────────────────┐
│   CUB-200 Bird Classification           │
├─────────────────────────────────────────┤
│  Model: ConvNeXt-Base (Optimized)       │
│  Val Acc: 91.0%                         │
├─────────────────────────────────────────┤
│   Upload Image                          │
│  [Choose File: bird.jpg]                │
│                                         │
│   Prediction: American Goldfinch        │
│  Confidence: 94.23%                     │
│                                         │
└─────────────────────────────────────────┘
```

##  Results

### Validation Accuracy by Model Type

```
ConvNeXt-Base (Optimized):  ████████████████████████ 91.0%
Vision Transformer:         ███████████████████      77.0%
ConvNeXt-Tiny:             ███████████████████      76.5%
EfficientNetV2-B0:         ██████████████████       76.5%
```

### Key Insights

 **Best Overall**: ConvNeXt-Base with advanced augmentation (~91%)
 **Best Efficiency**: EfficientNetV2-B0 (7M params, 76.5%, fast inference)
 **Best Balance**: ConvNeXt-Tiny (28M params, 76.5%, moderate speed)

### Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| **Overfitting** (Train 100%, Val 77%) | Label smoothing, dropout, augmentation |
| **Class Similarity** (200 similar species) | Part-based attention, fine-grained features |
| **Model Size** (86M+ parameters) | EfficientNet variants, knowledge distillation |
| **Training Time** (6+ hours) | Mixed precision, gradient accumulation |

##  Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


##  Acknowledgments
- **Dataset**: CUB-200-2011 by Wah et al., Caltech-UCSD
- **Libraries**: PyTorch, timm (Ross Wightman), Streamlit
- **Architectures**: 
  - Vision Transformer (Dosovitskiy et al., 2020)
  - ConvNeXt (Liu et al., 2022)
  - EfficientNetV2 (Tan & Le, 2021)

##  References

1. Wah, C., Branson, S., Welinder, P., Perona, P., & Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset*.
2. Dosovitskiy, A., et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR.
3. Liu, Z., et al. (2022). *A ConvNet for the 2020s*. CVPR.
4. Tan, M., & Le, Q. (2021). *EfficientNetV2: Smaller Models and Faster Training*. ICML.
5. Cubuk, E. D., et al. (2020). *RandAugment: Practical automated data augmentation*. CVPR Workshop.
6. Yun, S., et al. (2019). *CutMix: Regularization Strategy to Train Strong Classifiers*. ICCV.

---

<div align="center">

**Made with  for Fine-Grained Visual Recognition**


</div>
