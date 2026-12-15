# FDIA Localization and State Recovery in Smart Grids

## Overview

This repository provides source code, simulation models, and supporting materials associated with our published research on false data injection attacks (FDIAs) in smart grids.

Our research focuses on:

- False data injection attack detection and localization
- Power system state recovery
- Graph neural networks
- Transformer-based deep learning
- Spatiotemporal feature extraction
- Cybersecurity and resilience in smart grids

## Publications and Source Code

| No. | Publication | Journal | Year | Resources |
|:---:|:------------|:--------|:----:|:---------:|
| 1 | A transformer and CNN-based hybrid model for localization detection of false data injection attacks in smart grids | Sustainable Energy, Grids and Networks | 2026 | [Paper](https://doi.org/10.1016/j.segan.2026.102150) · [Code](./2026-SEGAN-Transformer-CNN/2026-SEGAN-Transformer-CNN/) |
| 2 | Cyber-Attack Resilience in Smart Grids: A Swin Transformer-Based FDIA Detection and Recovery Framework | IEEE Internet of Things Journal | 2026 | [Paper](https://doi.org/10.1109/JIOT.2025.3646214) · [Code](./2026-JIOT-Swin-Transformer/) |

## Publication Details

### 1. Transformer-CNN for FDIA Localization

**Title:** A transformer and CNN-based hybrid model for localization detection of false data injection attacks in smart grids

**Authors:** Huan Pan, Hang Yang, Chunning Na, and Jiayi Jin

**Journal:** Sustainable Energy, Grids and Networks

**Volume:** 45, 2026, Article 102150

**DOI:** https://doi.org/10.1016/j.segan.2026.102150

**Source Code:** [View Code](./2026-SEGAN-Transformer-CNN/2026-SEGAN-Transformer-CNN/)

**Available materials:**

- Transformer-CNN model implementation
- Model training script
- Model evaluation script
- Software environment information

### 2. Swin Transformer for FDIA Detection and State Recovery

**Title:** Cyber-Attack Resilience in Smart Grids: A Swin Transformer-Based FDIA Detection and Recovery Framework

**Authors:** Mengna Sun, Huan Pan, Jingang Lai, Chunning Na, and Hu Li

**Journal:** IEEE Internet of Things Journal

**Volume:** 13, No. 5, March 2026

**DOI:** https://doi.org/10.1109/JIOT.2025.3646214

**Source Code:** [View Code](./2026-JIOT-Swin-Transformer/)

**Available materials:**

- Edge convolutional network (ECN) implementation
- Swin Transformer model implementation
- FDIA detection and localization scripts
- State recovery example for the IEEE 118-bus system
- Measurement noise experiment for the IEEE 300-bus system
- Software dependency information

**Test systems:**

| Test System | Source Code |
|:------------|:-----------:|
| IEEE 14-bus system | [View](./2026-JIOT-Swin-Transformer/IEEE14/) |
| IEEE 39-bus system | [View](./2026-JIOT-Swin-Transformer/IEEE39/) |
| IEEE 118-bus system | [View](./2026-JIOT-Swin-Transformer/IEEE118/) |
| IEEE 300-bus system | [View](./2026-JIOT-Swin-Transformer/IEEE300/) |

## Software Requirements

The implementations use the following software packages, depending on the specific project:

- Python
- PyTorch
- PyTorch Geometric
- TensorFlow
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib

Please refer to the README file in each project directory for specific requirements and instructions.

## Data Availability

The original simulation datasets and pretrained model weights are not included in the current releases.

The source code is provided for academic research and methodological reference. Users are required to prepare compatible datasets for model training and evaluation.

The distributed scripts have not been independently tested end to end in their current form.

## Citation

If you use the source code, models, or supporting materials provided in this repository, please cite the corresponding original publications.

## Contact

**Prof. Huan Pan**

School of Electronic and Electrical Engineering  
Ningxia University  
Yinchuan 750021, China  

Email: ph2012@nxu.edu.cn

## Updates

Additional source code and supporting materials will be added as our research progresses.
