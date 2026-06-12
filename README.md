# ASSFMamba2

Official PyTorch implementation of **ASSFMamba2: Adaptive Spatial-Spectral Fusion via Mamba2 for Hyperspectral Image Classification**.

ASSFMamba2 is an image-level hyperspectral image classification framework based on Mamba2. It contains three main components:

* **Spectral Mamba2 Block (SpeMB)** for long-range spectral dependency modeling.
* **Spatial Mamba2 Block (SpaMB)** for global spatial context modeling.
* **Adaptive Spatial-Spectral Fusion (ASSF)** for dynamic integration of spatial and spectral features.

The model performs pixel-wise classification on the whole hyperspectral image and is evaluated on four benchmark datasets: Pavia University, Houston2013, WHU-Hi-HanChuan, and WHU-Hi-HongHu.

## Requirements

The code is implemented with PyTorch. The main dependencies are:

```bash
python >= 3.8
torch >= 2.0
numpy
scipy
scikit-learn
einops
mamba-ssm
```

You can install the basic dependencies with:

```bash
pip install torch numpy scipy scikit-learn einops
pip install mamba-ssm
```

## Dataset Preparation

Please download the hyperspectral datasets from their official sources and organize them as follows:

```text
data/
├── PaviaU/
├── Houston/
├── HanChuan/
└── HongHu/
```

Each dataset folder should contain the hyperspectral image and the corresponding ground-truth label file.

The datasets used in this paper are:

* Pavia University
* Houston2013
* WHU-Hi-HanChuan
* WHU-Hi-HongHu

## Training

To train ASSFMamba2, run:

```bash
python train.py --dataset_index 0
```

The dataset index is defined as:

```text
0: Pavia University
1: WHU-Hi-HanChuan
2: WHU-Hi-HongHu
3: Houston2013
```

If you keep the original script name, you can run:

```bash
python train_MambaHSI.py --dataset_index 0
```

The default settings follow the experimental configuration in the paper:

```text
Training samples per class: 30
Validation samples per class: 10
Hidden dimension: 128
Spectral group number: 4
Learning rate: 0.0003
Batch size: 1
Optimizer: Adam
```

## Model

The core model is ASSFMamba2, which consists of:

```text
Input HSI
  └── Embedding and Downsampling
        ├── Spectral Mamba2 Block
        ├── Spatial Mamba2 Block
        └── Adaptive Spatial-Spectral Fusion
              └── Residual Classifier
                    └── Pixel-wise prediction
```

The ASSF module dynamically fuses spatial and spectral features through:

1. Pixel-wise soft gating.
2. Cross-modality interaction.
3. Channel-wise recalibration.
4. Final feature fusion.

## Results

ASSFMamba2 achieves competitive performance on four widely used HSI classification benchmarks, including Pavia University, Houston2013, WHU-Hi-HanChuan, and WHU-Hi-HongHu.

The evaluation metrics include:

* Overall Accuracy (OA)
* Average Accuracy (AA)
* Kappa coefficient

Please refer to the paper for detailed quantitative results and visual comparisons.

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{li2026assfmamba2,
  title={ASSFMamba2: Adaptive Spatial-Spectral Fusion via Mamba2 for Hyperspectral Image Classification},
  author={Li, Xingqiao and Li, Yapeng and Liu, Youfa and Du, Bo},
  journal={Computational Intelligence},
  year={2026}
}
```

## Acknowledgement

This implementation is built with PyTorch and Mamba2. We thank the authors of the open-source Mamba and hyperspectral image classification communities for their valuable contributions.

## License

This project is released for academic research use.
