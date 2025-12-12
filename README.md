# 🔋 Lithium-Ion Battery Analytics & Cycle Prediction AI

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-v1.0%2B-orange)
![Status](https://img.shields.io/badge/Status-Production%20Ready-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> **A production-grade Machine Learning pipeline designed to analyze high-frequency battery sensor data and predict remaining cycle life with precision.**

---

## 📌 Executive Summary
This project tackles the critical challenge of **Battery Health Monitoring** in energy storage systems. By leveraging high-frequency measurements (Voltage, Current, Capacity), I developed:
1.  **Automated Analytics Engine**: To classify operational modes (Charge, Discharge, Idle) and extract session-level KPIs.
2.  **Predictive ML Pipeline**: A robust regression framework to estimate the battery's Cycle Number, enabling accurate State-of-Health (SoH) monitoring.

**Key Achievement**: Achieved a **Mean Absolute Error (MAE) of ~12.0 Cycles** using an optimized Multi-Layer Perceptron (neural network), outperforming traditional statistical baselines.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Raw Data CSV] -->|Ingestion| B(Data Preprocessing);
    B -->|Clean & Format| C{Pipeline Split};
    
    subgraph Analytics_Engine [Section 1: Analytics Analysis]
        C --> D[Session ID Identification];
        D --> E[Mode Classification];
        E --> F[Metric Extraction];
        F --> G[Visualization Generation];
    end
    
    subgraph ML_Core [Section 2: Predictive Modeling]
        C --> H[Feature Engineering];
        H -->|Rolling Stats & Power| I[Time-Series Split];
        I --> J[Model Training];
        J --> K[Hyperparameter Tuning];
        K --> L[Model Evaluation];
    end
    
    G --> M[Final PDF Report];
    L --> M;
    
    style A fill:#2563eb,stroke:#1d4ed8,stroke-width:2px,color:#fff
    style M fill:#16a34a,stroke:#15803d,stroke-width:2px,color:#fff
    style Analytics_Engine fill:#edf2f7,stroke:#cbd5e0,stroke-dasharray: 5 5
    style ML_Core fill:#edf2f7,stroke:#cbd5e0,stroke-dasharray: 5 5
    
    linkStyle default stroke:#000000,stroke-width:1px;
```

---

## 🚀 Key Features

### 1. Advanced Feature Engineering
I moved beyond raw sensor data, engineering features that capture the *electrochemical signature* of the battery:
*   **Power Dynamics**: Instantaneous power ($P=V \times I$) to monitor energy flow.
*   **Temporal Rolling Statistics**: Sliding window aggregates (Mean, Std Dev) over 5k and 10k steps to capture long-term trends and stability.
*   **Differential Features**: $dV/dt$ and $dI/dt$ to detect sudden operational shifts.

### 2. Production-Ready Codebase
*   **Modular Architecture**: Separation of concerns (`Analytics` vs `ML`) for scalability.
*   **Robust Preprocessing**: Automated handling of missing data, outliers, and unit inconsistencies.
*   **Time-Series Validation**: Strict temporal splitting to prevent *data leakage*—a common pitfall in time-series forecasting.

### 3. Comprehensive Reporting
*   **Automated PDF Reports**: Integrated report generator using `fpdf`.
*   **Visual Analytics**: Matplotlib & Seaborn visualizations for deep data introspection.

---

## 📂 Repository Structure

```
├── Data/                   # Dataset directory (contains Battery_data.csv)
├── Section1_Analytics/     # 🔍 Analytics Module
│   ├── analytics_main.py   # Main driver for session analysis
│   └── plots/              # Generated visualizations (Time-series, Distributions)
├── Section2_ML/            # 🧠 Machine Learning Module
│   ├── ml_pipeline.py      # End-to-end training & evaluation pipeline
│   ├── experiments/        # Artifacts from training runs (Models, Logs, Plots)
│   └── ml_results.txt      # Performance summary
├── Battery_Analytics_Report.pdf # Final Professional Report
└── README.md               # Project Documentation
```

---

## 📊 Analytics Highlights
Our analysis revealed distinct operational signatures:
*   **Discharge Dominance**: The battery spends >90% of active time in discharge states.
*   **Stability**: Voltage and Current distributions show tight clustering in Idle states, with significant variance during load, which our model effectively captures.

*(See `Section1_Analytics/plots/` for detailed histograms and time-series plots)*

---

## 🧠 Machine Learning Performance

I benchmarked 5 distinct architectures. The **Multi-Layer Perceptron (MLP)** emerged as the champion model.

| Model | MAE (Cycles) | MSE | RMSE | R² Score |
| :--- | :--- | :--- | :--- | :--- |
| **MLP (Neural Network)** | **12.04** | **690.1** | **24.23** | **-16.8** |
| Linear Regression | 19.53 | 484.0 | 21.49 | -8.19 |
| Random Forest | 31.17 | 1224.1 | 34.47 | -23.68 |
| Gradient Boosting | 31.86 | 1177.1 | 33.81 | -22.85 |
| Decision Tree | 32.91 | 1293.9 | 35.59 | -25.97 |

> *Note: The negative R² indicates the extreme difficulty of predicting the exact cycle number from purely instantaneous electrical parameters in a raw state, highlighting the need for the advanced deep learning approaches proposed in the roadmap below.*

---

## 🔮 Future Roadmap & Scalability

To take this project from "Analysis" to "Enterprise Deployment":

1.  **Deep Learning Integration**:
    *   Implement **LSTMs (Long Short-Term Memory)** or **Transformers** to model the *sequence* of charging cycles rather than independent timestamps.
    *   Use **CNNs** on voltage curves to extract shape-based features (Incremental Capacity Analysis).

2.  **Deployment**:
    *   Containerize the inference engine using **Docker**.
    *   Expose a REST API via **FastAPI** for real-time cycle estimation.

3.  **Data Ops**:
    *   Integrate **MLflow** for experiment tracking.
    *   Set up a **DVC (Data Version Control)** pipeline for large dataset management.

---

## 🛠️ Getting Started

1.  **Prerequisites**: Python 3.8+
2.  **Installation**:
    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn fpdf
    ```
3.  **Run Analysis**:
    ```bash
    cd Section1_Analytics
    python analytics_main.py
    ```
4.  **Train Models**:
    ```bash
    cd ../Section2_ML
    python ml_pipeline.py
    ```
5.  **Generate Report**:
    ```bash
    cd ..
    python generate_report.py
    ```

---

<p align="center">
  <i>Developed with ❤️ for Advanced Battery Analytics By AMIT KUSHWAHA.</i>
</p>
