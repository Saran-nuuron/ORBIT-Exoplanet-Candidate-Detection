<div align="center">

# 🪐 ORBIT

### Exoplanet Candidate Detection Using Deep Learning

**Exploring worlds beyond our solar system through the power of Deep Learning.**

![Python](https://img.shields.io/badge/Python-3.14.7-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep_Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![NASA](https://img.shields.io/badge/NASA-Kepler-0B3D91?style=for-the-badge&logo=nasa&logoColor=white)

![Accuracy](https://img.shields.io/badge/Accuracy-94.98%25-00C853?style=flat-square)
![Precision](https://img.shields.io/badge/Precision-91.94%25-0088FF?style=flat-square)
![F1 Score](https://img.shields.io/badge/F1_Score-88.63%25-FF9800?style=flat-square)
![ROC AUC](https://img.shields.io/badge/ROC--AUC-0.9856-9C27B0?style=flat-square)

**Day 05 | Machine Learning Project Series**

[Notebook](./ORBIT.ipynb) • [Performance Report](./ORBIT_Performance.csv) • [Predictions](./ORBIT_Final_Predictions.png) • [Dataset](https://drive.google.com/drive/folders/1Gw-o7sgWC1Y_mlaehN85qH5XC161EHSE?usp=sharing)

</div>

---

## 🌌 Project Overview

What if a neural network could identify the signature of a distant planet from subtle variations in the brightness of a star?

ORBIT is a deep learning project that analyzes stellar light curves from NASA's Kepler Space Telescope to distinguish exoplanet candidates from astrophysical false positives and non-transiting phenomena.

The project uses a Dual-Input One-Dimensional Convolutional Neural Network (1D CNN) to analyze stellar brightness patterns at two different scales.

On 1,574 held-out signals from 1,499 unique stars, ORBIT achieved 94.98% classification accuracy and a ROC-AUC of 0.9856.

## 🏆 Key Results

| Performance Metric | Result |
|---|---:|
| Accuracy | **94.98%** |
| Precision | **91.94%** |
| Recall | **85.56%** |
| F1 Score | **88.63%** |
| ROC-AUC | **0.9856** |
| PR-AUC | **0.9334** |
| False Positive Rate | 2.22% |
| Specificity | 97.78% |
| Total Test Samples | 1,574 |
| Unique Test Stars | 1,499 |
| Correct Predictions | 1,495 |

![ORBIT Model Evaluation](./ORBIT_Model_Evaluation.png)

---

## 🔭 Scientific Background

### The Transit Method

When a planet passes between its host star and an observer, it blocks a small fraction of the star's light. This produces a temporary decrease in observed stellar brightness.

By analyzing these variations over time, astronomers can identify potential planetary transits.

However, several other phenomena can produce similar signals.

- Eclipsing binary stars
- Stellar variability
- Instrumental noise
- Systematic measurement errors
- Other astrophysical phenomena

ORBIT learns patterns in these signals to classify potential exoplanet candidates.

---

## 🎯 Project Objectives

- Analyze real astronomical observations from NASA's Kepler mission.
- Identify potential planetary transit signatures.
- Distinguish planetary candidates from false positives.
- Develop a dual-input deep learning architecture.
- Address class imbalance using weighted learning.
- Prevent star-level data leakage.
- Optimize the classification decision threshold.
- Evaluate model generalization on previously unseen stars.

---

## 📚 Dataset

The project uses preprocessed NASA Kepler Data Release 24 (DR24) Threshold Crossing Events (TCEs) distributed through Google Research's AstroNet project.

Each observation represents a potential transit-like signal.

| Property | Description |
|---|---|
| Mission | NASA Kepler Space Telescope |
| Data Release | DR24 |
| Data Format | TFRecord |
| Original Samples | 15,737 |
| Final Samples After Star Separation | 13,300 |
| Global View Length | 2,001 |
| Local View Length | 201 |
| Classification Type | Binary Classification |
| Learning Approach | Supervised Deep Learning |

### Dataset Sources

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [Google Research — AstroNet](https://github.com/google-research/exoplanet-ml/blob/master/exoplanet-ml/astronet/README.md)
- [Download Preprocessed Kepler Dataset](https://drive.google.com/drive/folders/1Gw-o7sgWC1Y_mlaehN85qH5XC161EHSE?usp=sharing)

### Original Target Classes

| Label | Description | Binary Encoding |
|---|---|---:|
| PC | Planet Candidate | 1 |
| AFP | Astrophysical False Positive | 0 |
| NTP | Non-Transiting Phenomenon | 0 |

### Input Features

| Feature | Description | Usage |
|---|---|---|
| `global_view` | Phase-folded brightness across the orbital period | CNN Input |
| `local_view` | Detailed brightness around the transit event | CNN Input |
| `av_training_set` | Reference classification label | Target |
| `kepid` | Unique Kepler star identifier | Data leakage prevention |

The existing automated classification feature, `av_pred_class`, was excluded from the model inputs to reduce the risk of target leakage.

---

## ⚙️ Machine Learning Concepts Implemented

- Supervised Learning
- Deep Learning
- Time Series Classification
- One-Dimensional Convolutional Neural Networks
- Multi-Input Neural Networks
- Feature Fusion
- Binary Classification
- Exploratory Data Analysis
- Class Imbalance Handling
- Batch Normalization
- Dropout Regularization
- Early Stopping
- Learning Rate Scheduling
- Model Checkpointing
- Decision Threshold Optimization
- Group-Based Data Separation
- Generalization Analysis
- Classification Error Analysis

---

## 🔄 Project Pipeline

```mermaid
flowchart TD

    A[NASA Kepler TFRecord Dataset]
    B[Data Extraction and Inspection]
    C[Exploratory Data Analysis]
    D[Label Encoding and Preprocessing]
    E[Star-Level Data Separation]
    F[Class Weight Calculation]
    G[Dual-Input 1D CNN]
    H[Model Training and Validation]
    I[Decision Threshold Optimization]
    J[Independent Test Evaluation]
    K[Prediction Visualization]
    L[Performance Analysis and Export]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L

    style A fill:#0B3D91,color:#FFFFFF
    style G fill:#6A1B9A,color:#FFFFFF
    style I fill:#B45309,color:#FFFFFF
    style J fill:#00796B,color:#FFFFFF
    style L fill:#166534,color:#FFFFFF
```

---

## 🛡️ Data Leakage Prevention

During preprocessing, 849 overlapping star identifiers were discovered between the original training and validation datasets.

Different signals originating from the same star may share characteristics that influence model evaluation.

To address this issue, ORBIT implements star-level separation using unique Kepler IDs.

### Dataset Distribution

| Dataset | Original Samples | Final Samples |
|---|---:|---:|
| Training | 12,589 | 10,305 |
| Validation | 1,574 | 1,421 |
| Testing | 1,574 | 1,574 |
| **Total** | **15,737** | **13,300** |

### Final Overlap Verification

| Dataset Comparison | Overlapping Stars |
|---|---:|
| Training vs Validation | 0 |
| Training vs Testing | 0 |
| Validation vs Testing | 0 |

The original testing samples were preserved.

Only star identifiers from the test set were accessed during the separation process. Test brightness data and labels were reserved for final evaluation.

This allows the model to be evaluated on stars that were absent from both training and validation.

---

## 🧠 Neural Network Architecture

ORBIT uses two independent CNN branches to extract complementary features from stellar light curves.

### Global Branch

Analyzes the broader brightness pattern across the phase-folded orbital period.

### Local Branch

Analyzes the detailed shape and surrounding structure of a potential transit event.

### Feature Fusion

Both branches are combined through concatenation, followed by fully connected layers that generate the final candidate score.

```mermaid
flowchart TD

    A["Global Input — 2001 × 1"]
    B["Local Input — 201 × 1"]

    C["Conv1D — 16 Filters"]
    D["Conv1D — 16 Filters"]

    E["Conv1D — 32 Filters"]
    F["Conv1D — 32 Filters"]

    G["Conv1D — 64 Filters"]
    H["Conv1D — 64 Filters"]

    I["Flatten — 1280 Features"]
    J["Flatten — 1600 Features"]

    K["Feature Fusion — 2880 Features"]

    L["Dense — 128 Neurons"]
    M["Dropout — 40%"]
    N["Dense — 64 Neurons"]
    O["Dropout — 30%"]

    P["Sigmoid Output"]
    Q["Planet Candidate"]
    R["Non-Planet Signal"]

    A --> C --> E --> G --> I
    B --> D --> F --> H --> J

    I --> K
    J --> K

    K --> L --> M --> N --> O --> P

    P -->|Above or equal to threshold| Q
    P -->|Below threshold| R

    style A fill:#0B3D91,color:#FFFFFF
    style B fill:#0B3D91,color:#FFFFFF
    style K fill:#6A1B9A,color:#FFFFFF
    style P fill:#B45309,color:#FFFFFF
    style Q fill:#166534,color:#FFFFFF
    style R fill:#991B1B,color:#FFFFFF
```

Each convolutional block includes ReLU activation, batch normalization and max pooling.

### Architecture Specifications

| Component | Configuration |
|---|---|
| Architecture | Dual-Input 1D CNN |
| CNN Branches | 2 |
| Convolutional Layers | 6 |
| Kernel Size | 5 |
| Filters per Branch | 16 → 32 → 64 |
| Global Pooling Sizes | 5 → 5 → 4 |
| Local Pooling Sizes | 2 → 2 → 2 |
| Global Features | 1,280 |
| Local Features | 1,600 |
| Combined Features | 2,880 |
| Hidden Dense Layers | 128 → 64 |
| Dropout Rates | 0.4 and 0.3 |
| Hidden Activation | ReLU |
| Output Activation | Sigmoid |
| Total Parameters | 403,969 |
| Trainable Parameters | 403,521 |
| Non-Trainable Parameters | 448 |

---

## 🏋️ Model Training

The model was trained using cost-sensitive learning and monitored using validation Precision-Recall AUC.

PR-AUC was selected as the primary validation metric because the dataset contains substantially fewer planet candidates than non-planet signals.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 64 |
| Maximum Epochs | 30 |
| Completed Epochs | 11 |
| Best Epoch | 5 |
| Early Stopping Patience | 6 |
| Learning Rate Reduction Factor | 0.5 |
| Learning Rate Patience | 2 |
| Minimum Learning Rate | 0.000001 |
| Monitoring Metric | Validation PR-AUC |
| Random Seed | 42 |

### Training Techniques

- **Early Stopping** — Stops training when validation performance stops improving.
- **Model Checkpointing** — Saves the model with the highest validation PR-AUC.
- **Learning Rate Scheduling** — Reduces the learning rate when performance plateaus.
- **Class Weighting** — Increases the training penalty for errors involving the minority class.
- **Dropout** — Reduces dependence on individual neurons.
- **Batch Normalization** — Helps stabilize training.

### Training and Validation Curves

![ORBIT Training Analysis](./ORBIT_Training_Analysis.png)

### Best Epoch Performance

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 93.09% | 90.85% |
| Loss | 0.1585 | 0.2538 |
| Precision | 79.53% | 72.66% |
| Recall | 96.37% | 95.99% |
| ROC-AUC | 0.9830 | 0.9734 |
| PR-AUC | 0.9380 | 0.8830 |

Validation PR-AUC reached its highest value at Epoch 5. Continued training improved training metrics while validation PR-AUC gradually declined, indicating emerging overfitting.

The best checkpoint was restored for subsequent evaluation.

---

## 🎯 Decision Threshold Optimization

The default binary classification threshold of 0.50 provided high recall but generated more false positives.

The validation precision-recall curve was used to identify the threshold that maximized the F1 score.

### F1 Score

$$
F_1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
$$

### Validation Performance Comparison

| Metric | Default Threshold | Optimized Threshold | Change |
|---|---:|---:|---:|
| Threshold | 0.5000 | 0.8956 | — |
| Accuracy | 90.85% | 93.38% | +2.53 pp |
| Precision | 72.66% | 86.39% | +13.73 pp |
| Recall | 95.99% | 84.26% | -11.73 pp |
| F1 Score | 82.71% | 85.31% | +2.60 pp |

*pp = percentage points*

The optimized threshold improved precision and F1 score at the cost of reduced recall.

The selected threshold was frozen before final testing. Its full-precision value was retained during evaluation.

---

## 📊 Final Test Results

The final model was evaluated on 1,574 previously unseen signals originating from 1,499 unique stars.

### Validation vs Testing

| Metric | Validation | Testing |
|---|---:|---:|
| Accuracy | 93.38% | **94.98%** |
| Precision | 86.39% | **91.94%** |
| Recall | 84.26% | **85.56%** |
| F1 Score | 85.31% | **88.63%** |
| ROC-AUC | 0.9734 | **0.9856** |
| PR-AUC | 0.8830 | **0.9334** |

### Confusion Matrix

| Actual / Predicted | Non-Planet Signal | Planet Candidate |
|---|---:|---:|
| Non-Planet Signal | 1,187 (TN) | 27 (FP) |
| Planet Candidate | 52 (FN) | 308 (TP) |

### Detection Summary

| Result | Count |
|---|---:|
| Total Test Samples | 1,574 |
| Actual Planet Candidates | 360 |
| Predicted Planet Candidates | 335 |
| Correctly Detected Candidates | 308 |
| Correctly Rejected Signals | 1,187 |
| False Alarms | 27 |
| Missed Candidates | 52 |
| Total Correct Predictions | 1,495 |
| Total Incorrect Predictions | 79 |

Of the 335 signals classified as planet candidates, 308 matched the reference candidate labels.

The model successfully identified 85.56% of all labelled planet candidates in the test dataset.

---

## 🛰️ Prediction Visualization

The following visualization presents individual examples of correct and incorrect predictions across both global and local light curve representations.

![ORBIT Final Predictions](./ORBIT_Final_Predictions.png)

### Example Predictions

| Kepler Star ID | Reference Label | Prediction | Model Score | Outcome |
|---|---|---|---:|---|
| KIC 9995771 | PC | Candidate | 0.9896 | True Positive |
| KIC 6974111 | AFP | Non-Planet | 0.0000 | True Negative |
| KIC 3230753 | AFP | Candidate | 0.9615 | False Positive |
| KIC 5809890 | PC | Non-Planet | 0.8164 | False Negative |

### Error Analysis

The false positive example demonstrates how an astrophysical phenomenon can produce a transit-like brightness pattern that resembles a planetary candidate.

The false negative example received a model score of 0.8164, which fell below the selected classification threshold of 0.8956.

These examples highlight the importance of threshold selection, uncertainty analysis and additional scientific validation.

Model scores represent sigmoid outputs. Probability calibration has not been evaluated.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network development |
| NumPy | Numerical computation |
| Pandas | Data manipulation and reporting |
| Matplotlib | Scientific visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Evaluation and threshold optimization |
| Jupyter Notebook | Interactive experimentation |
| VS Code | Development environment |
| GitHub | Version control and documentation |

---

## 📁 Repository Contents

| File | Description |
|---|---|
| [ORBIT.ipynb](./ORBIT.ipynb) | Complete data processing, training and evaluation notebook |
| [ORBIT_Final_Predictions.png](./ORBIT_Final_Predictions.png) | Correct and incorrect prediction examples |
| [ORBIT_Model_Evaluation.png](./ORBIT_Model_Evaluation.png) | Confusion matrix, ROC curve and precision-recall curve |
| [ORBIT_Training_Analysis.png](./ORBIT_Training_Analysis.png) | Training and validation learning curves |
| [ORBIT_Performance.csv](./ORBIT_Performance.csv) | Final numerical performance report |
| README.md | Project documentation |
| .gitignore | Git exclusion configuration |

The original dataset, virtual environment and trained model files are excluded from this repository.

The notebook contains the code required to train the model and reproduce the exported artifacts.

---

## 💻 Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Saran-nuuron/ORBIT-Exoplanet-Candidate-Detection.git
```

```bash
cd ORBIT-Exoplanet-Candidate-Detection
```

### 2. Create a Virtual Environment

The original experiment used Python 3.14.7 on Windows.

```powershell
python -m venv .venv
```

### 3. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.\.venv\Scripts\python.exe -m pip install tensorflow==2.22.1 numpy pandas matplotlib seaborn scikit-learn ipykernel
```

### 4. Download the Dataset

Download the preprocessed TFRecord dataset from the following source.

[Google Research AstroNet — Kepler Dataset](https://drive.google.com/drive/folders/1Gw-o7sgWC1Y_mlaehN85qH5XC161EHSE?usp=sharing)

Create a folder named `data` inside the repository directory and extract the TFRecord files into it.

| Dataset Partition | Expected Files |
|---|---:|
| Training | 8 |
| Validation | 1 |
| Testing | 1 |
| Total | 10 |

### 5. Configure the Dataset Path

Open `ORBIT.ipynb` and replace the machine-specific dataset path with the following relative path.

```python
from pathlib import Path

data_path = Path("data")
```

Run the notebook from the repository root.

### 6. Execute the Notebook

1. Open the repository in VS Code.
2. Install the Python and Jupyter extensions if required.
3. Open `ORBIT.ipynb`.
4. Select the `.venv` Python kernel.
5. Execute the notebook cells sequentially.

Training results may vary slightly depending on hardware, library versions and numerical operations.

---

## 📦 Generated Artifacts

Executing the complete notebook generates an `ORBIT_Results` directory containing 14 exported files.

### Model Artifacts

- `ORBIT_Best_Model.keras`
- `ORBIT_Config.json`
- `ORBIT_Threshold.npy`

### Performance Reports

- `ORBIT_Performance.csv`
- `ORBIT_Predictions.csv`
- `ORBIT_Predicted_Candidates.csv`
- `ORBIT_Misclassified.csv`
- `ORBIT_Threshold_Comparison.csv`
- `ORBIT_Training_History.csv`

### Visualizations

- `ORBIT_Light_Curves.png`
- `ORBIT_Training_Analysis.png`
- `ORBIT_Threshold_Optimization.png`
- `ORBIT_Model_Evaluation.png`
- `ORBIT_Final_Predictions.png`

---

## 🧩 Challenges and Solutions

| Challenge | Solution |
|---|---|
| Complex astronomical time-series data | Dual-input 1D convolutional architecture |
| Different transit scales | Global and local light curve representations |
| Class imbalance | Balanced class weights |
| Overlapping star identifiers | Group-based data separation |
| Overfitting | Dropout and early stopping |
| Learning rate plateaus | ReduceLROnPlateau |
| Excessive false positives | Validation-based threshold optimization |
| Misleading accuracy on imbalanced data | Precision, recall, F1 score and PR-AUC |
| Model selection | Best validation PR-AUC checkpoint |

---

## 💡 Key Learnings

- Understanding astronomical time-series data and planetary transit signatures.
- Processing large collections of TFRecord observations.
- Developing multi-input neural networks using the Keras Functional API.
- Combining complementary features through feature fusion.
- Identifying and preventing group-level data leakage.
- Evaluating imbalanced classification problems.
- Understanding the trade-off between precision and recall.
- Selecting decision thresholds using validation data.
- Investigating model errors through scientific visualization.
- Building a reproducible machine learning workflow.

---

## ⚠️ Limitations

- The model was evaluated on a single preprocessed Kepler DR24 dataset.
- Planet candidate labels do not establish confirmed planetary discoveries.
- The model classifies previously detected transit-like events rather than searching raw stellar observations for new events.
- The final model missed 52 labelled planet candidates.
- Some astrophysical false positives closely resemble planetary transits.
- The classification threshold was optimized for F1 score. Scientific discovery workflows may prioritize higher recall.
- Independent validation on observations from other missions remains necessary.
- Model interpretability and probability calibration have not yet been evaluated.

---

## 🔮 Future Improvements

- Evaluate the architecture on NASA TESS observations.
- Explore Transformer-based time series classification.
- Compare CNN, CNN-LSTM and Transformer architectures.
- Investigate explainable AI using 1D Grad-CAM.
- Implement probability calibration.
- Explore cost-sensitive threshold selection.
- Perform grouped cross-validation.
- Investigate additional stellar and orbital features.
- Develop an automated candidate-ranking pipeline.
- Evaluate independent astronomical datasets.

---

## 📖 References and Acknowledgements

This project builds upon publicly available astronomical observations and research in deep learning for exoplanet identification.

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [NASA Kepler Mission](https://science.nasa.gov/mission/kepler/)
- [Google Research — Exoplanet Machine Learning](https://github.com/google-research/exoplanet-ml)
- [AstroNet — Deep Learning for Exoplanet Identification](https://github.com/google-research/exoplanet-ml/tree/master/exoplanet-ml/astronet)
- [Shallue & Vanderburg (2018) — Identifying Exoplanets with Deep Learning](https://arxiv.org/abs/1712.05044)
- [TensorFlow](https://www.tensorflow.org/)
- [Scikit-learn](https://scikit-learn.org/)

Special acknowledgement to NASA, the Kepler mission team and Google Research for making the observations and preprocessed datasets accessible.

The architecture implemented in ORBIT is an independently developed educational adaptation inspired by the dual-view approach used in AstroNet.

---

## 🚀 Machine Learning Project Series

This project is part of my ongoing journey to explore real-world challenges through Artificial Intelligence, Machine Learning and Deep Learning.

| Day | Project | Domain | Status |
|---|---|---|---|
| 04 | [SENTINEL](https://github.com/Saran-nuuron/SENTINEL-Spacecraft-Anomaly-Detection) | Spacecraft Anomaly Detection | ✅ Completed |
| 05 | ORBIT | Exoplanet Candidate Detection | ✅ Completed |
| 06 | Mars Rover Terrain Segmentation | Computer Vision | 🔜 Planned |
| 07 | Star Classification | Supervised Learning | 🔜 Planned |

---

## 👨‍💻 Author

### Saranraj V

B.E. Computer Science and Engineering  
Artificial Intelligence and Machine Learning  
Paavai Engineering College

**Areas of Interest**

Machine Learning • Deep Learning • Data Science • Artificial Intelligence • Space Technology

[![GitHub](https://img.shields.io/badge/GitHub-Saranraj_V-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Saran-nuuron)

---

## Disclaimer

ORBIT is an independent educational project developed using publicly available NASA mission data.

It is not affiliated with, endorsed by or developed on behalf of NASA or Google Research.

The predictions presented in this repository are experimental machine learning classifications and require further scientific validation.

---

<div align="center">

### 🪐 ORBIT

**1,499 Stars. 1,574 Signals. 403,969 Parameters.**

*Searching for the signatures of distant worlds in the light of distant stars.*

**Built with curiosity, Python and Deep Learning.**

⭐ If you found this project interesting, consider starring the repository.

</div>
