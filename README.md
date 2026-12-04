# ShirorekhaNet

PyTorch implementation of:

> **Towards Accurate Identification and Removal of Shirorekha from Off-line Handwritten Devanagari word Documents**
> Mohammad Idrees Bhat, B. Sharada, Sk. Md Obaidullah, Mohammad Imran
> *2020 17th International Conference on Frontiers in Handwriting Recognition (ICFHR)*

📄 **Paper:** [IEEE Xplore (ICFHR 2020)](https://doi.org/10.1109/ICFHR2020.2020.00051)
👤 **Author:** [@idrees11](https://github.com/idrees11)
📧 **Contact:** idrees11@yahoo.com

## Overview

Shirorekha is the horizontal headline that runs across characters in Devanagari script.
This project reformulates its identification and removal as a **3-class pixel classification**
task using an **Encoder–Decoder CNN (EDCNN)** called **ShirorekhaNet**.

| Label | Class      | Description              |
|-------|------------|--------------------------|
| 0     | Background | Non-ink region           |
| 1     | Character  | Character strokes        |
| 2     | Shirorekha | Horizontal headline      |

## Architecture

- 4 encoder blocks (Conv → BN → ReLU → MaxPool)
- Bottleneck (Conv → BN → ReLU → 50% Dropout)
- 4 decoder blocks (TransposedConv → BN → ReLU + skip connection)
- 1×1 output convolution → 3 classes
- Default **96 filters per layer** (best topology from the paper's grid search)

## Requirements

```bash
pip install torch torchvision Pillow numpy matplotlib
