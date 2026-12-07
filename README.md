
# Semantic V2X Communication with Safety-Priority Allocation

## Overview

A machine learning-based Semantic Vehicle-to-Everything (V2X) communication framework designed to prioritize safety-critical information under limited communication bandwidth.

The framework integrates camera, LiDAR and radar data to generate compact object-level semantic representations, predicts future safety risks and dynamically prioritizes information transmission based on object-level risk.

## Problem Statement

Conventional V2X communication faces several challenges:

- High bandwidth requirements for transmitting raw sensor data.
- Limited communication resources in dynamic vehicular environments.
- Unequal safety relevance of surrounding objects.
- Need for efficient identification and prioritization of high-risk road users.

This project addresses these challenges through multimodal semantic extraction, machine learning-based risk prediction and safety-aware bandwidth allocation.

## Key Features

- Multimodal sensor fusion using camera, LiDAR and radar.
- Unified 46-dimensional semantic feature representation.
- Random Forest-based future-risk prediction.
- Cross-dataset knowledge transfer.
- Object-level safety-risk estimation.
- Risk-aware semantic encoding and compression.
- Dynamic bandwidth allocation and quantization.
- Temporal prioritization and adaptation.

## System Architecture

```mermaid
flowchart TD
    A[Camera + LiDAR + Radar] --> B[Multimodal Semantic Extraction]
    B --> C[46-D Semantic Representation]
    D[Nexar Dataset] --> E[Random Forest Risk Model]
    C --> F[Transferable Feature Bridge]
    F --> G[Object-Level Risk Inference]
    E --> G
    G --> H[Risk-Aware Semantic Dataset]
    H --> I[Semantic Compression]
    I --> J[Risk Prediction]
    J --> K[Quantization and Safety-Priority Allocation]
    K --> L[Temporal Adaptation]
    L --> M[Performance Evaluation]
```

## Methodology

### Stage 1: Multimodal Semantic Feature Extraction

Multimodal perception data is extracted from the nuScenes dataset using three sensor modalities:

- CAM_FRONT
- LIDAR_TOP
- RADAR_FRONT

The extracted information is combined into a unified 46-dimensional semantic feature vector.

Additional motion and interaction features include:

- Object velocity
- Object acceleration
- Relative motion
- Closing speed
- Time-to-Collision (TTC) proxy
- Nearest-neighbour interactions
- Temporal trajectory information

A total of 39 samples from scene-0061 were processed, generating 4,699 object-frame observations across 227 persistent object instances.

### Stage 2: Machine Learning-Based Risk Prediction

A Random Forest model is trained using the Nexar dataset to predict future safety risks.

- Training dataset: 145 videos
- Testing dataset: 36 held-out videos
- Zero video overlap between training and testing datasets
- Eight common transferable features

A relative and rank-based feature bridge enables knowledge transfer between the Nexar and nuScenes datasets.

The trained model assigns a future-risk score to each object observation and categorizes it into:

- Low Risk
- Medium Risk
- High Risk

### Stage 3: Safety-Aware Semantic Communication

The risk-aware semantic dataset is used to optimize information transmission under bandwidth constraints.

The communication framework incorporates:

- Semantic feature compression
- Machine learning-based risk prediction
- Semantic quantization
- Safety-priority allocation
- Bandwidth-constrained semantic selection
- Temporal adaptation

High-risk objects receive greater communication priority, enabling efficient utilization of available bandwidth.

## Novelty

### Multimodal Semantic Representation

Integrates camera, LiDAR and radar information into a compact 46-dimensional object-level semantic representation instead of transmitting raw sensor data.

### Cross-Dataset Knowledge Transfer

Combines multimodal perception information from nuScenes with safety-risk knowledge learned from Nexar.

### Common Feature Bridge

Uses relative and rank-based features to enable compatibility between datasets with different feature representations.

### Risk-Aware Communication

Allocates communication resources based on predicted object-level safety risks rather than treating all surrounding objects equally.

### Temporal Adaptation

Incorporates temporal prioritization to account for dynamically changing object-level safety risks.

## Datasets

| Dataset | Purpose |
| --- | --- |
| nuScenes | Multimodal perception and semantic feature extraction |
| Nexar | Future-risk prediction and safety intelligence |

- [nuScenes Dataset](https://www.nuscenes.org/)

## Experimental Results

### Multimodal Semantic Extraction

| Parameter | Value |
| --- | ---: |
| Samples processed | 39 |
| Persistent object instances | 227 |
| Object-frame observations | 4,699 |
| Semantic feature dimensions | 46 |

### Risk Prediction and Knowledge Transfer

| Performance Metric | Result |
| --- | ---: |
| Training videos | 145 |
| Testing videos | 36 |
| Transferable features | 8 |
| Future-risk detection recall | 73.43% |
| Successful risk-score transfer | 100% |
| Mean transferred risk score | 0.3270 |
| Maximum transferred risk score | 0.6931 |

### Object-Level Risk Distribution

| Risk Category | Observations |
| --- | ---: |
| Low Risk | 1,909 |
| Medium Risk | 2,152 |
| High Risk | 638 |
| **Total** | **4,699** |

### High-Risk Recall vs Bandwidth Budget

The communication framework was evaluated across bandwidth budgets ranging from 10% to 70%.

Performance at a 30% bandwidth budget:

| Allocation Method | High-Risk Recall |
| --- | ---: |
| Learned ML | 75.76% |
| Adaptive Temporal | 73.48% |
| Risk-only Oracle | 98.48% |

The learned ML-based allocation approach achieves 75.76% high-risk recall using a 30% bandwidth budget, demonstrating its ability to prioritize safety-critical semantic information under constrained communication resources.

The Risk-only Oracle serves as a benchmark for comparative performance evaluation.

## Technical Concepts

- Semantic Communication
- Vehicle-to-Everything (V2X) Communication
- Multimodal Sensor Fusion
- Machine Learning
- Random Forest Classification
- Cross-Dataset Knowledge Transfer
- Feature Engineering
- Object-Level Risk Prediction
- Time-to-Collision Estimation
- Semantic Encoding and Compression
- Quantization
- Bandwidth Optimization
- Temporal Adaptation

## Applications

- Autonomous Driving Systems
- Intelligent Transportation Systems
- Cooperative Vehicular Perception
- Connected and Autonomous Vehicles
- Safety-Critical Wireless Communication
- Bandwidth-Efficient V2X Networks

## Implementation Status

- [x] Multimodal semantic feature extraction
- [x] Semantic dataset preparation
- [x] Machine learning-based risk prediction
- [x] Cross-dataset risk-score transfer
- [x] Risk-aware semantic encoding
- [x] Semantic compression and quantization
- [x] Safety-priority allocation
- [x] Temporal adaptation
- [x] Bandwidth-constrained performance evaluation
- [ ] Wireless communication-channel modelling
- [ ] Latency and packet-loss evaluation
- [ ] Extended dataset validation

## Future Scope

- Incorporate Rayleigh fading and Doppler effects into wireless channel simulations.
- Evaluate end-to-end communication latency and packet loss.
- Optimize machine learning-based safety-priority allocation.
- Improve temporal consistency and risk prediction performance.
- Extend validation to additional autonomous driving datasets.
- Conduct further V2X communication experiments under realistic wireless channel conditions.

## Conclusion

The proposed framework integrates multimodal perception, machine learning-based safety intelligence and semantic communication to enable bandwidth-efficient V2X information exchange.

By prioritizing safety-critical objects and transmitting compact semantic representations, the framework provides a foundation for intelligent, risk-aware communication in connected and autonomous vehicular environments.
