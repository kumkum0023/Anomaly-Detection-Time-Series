# Anomaly-Detection-Time-Series
## Project Overview

This repository contains my **PW Skills Data Science with GenAI | Python ML Module** assignment focused on **Anomaly Detection and Time Series Analysis**.

The assignment combines theoretical concepts with practical implementation using Python and Scikit-learn/Statsmodels.

The major topics covered are:

* Anomaly Detection
* Isolation Forest
* DBSCAN
* Local Outlier Factor (LOF)
* Time Series Decomposition
* Trend
* Seasonality
* Residuals
* Stationarity
* AR
* MA
* ARIMA
* SARIMA
* SARIMAX
* Time Series Forecasting
* Real-Time Anomaly Detection

---

## Objectives

The main objectives of this assignment are:

* Understand different types of anomalies.
* Understand point, contextual, and collective anomalies.
* Compare different anomaly detection algorithms.
* Implement Isolation Forest.
* Implement Local Outlier Factor.
* Understand DBSCAN for anomaly detection.
* Understand the components of a time series.
* Perform time series decomposition.
* Understand stationarity.
* Learn how to test and transform non-stationary time series.
* Understand AR, MA, ARIMA, SARIMA, and SARIMAX.
* Perform time series forecasting.
* Detect abnormal spikes and drops in real-time data.
* Design an anomaly detection workflow for power-grid monitoring.

---

## Assignment Structure

### Part A — Theoretical Questions

The assignment contains **5 theoretical questions**.

### Q1 — Anomaly Detection

Explains:

* What is Anomaly Detection?
* Point Anomalies
* Contextual Anomalies
* Collective Anomalies
* Real-world examples of anomalies

---

### Q2 — Anomaly Detection Algorithms

Comparison of:

* Isolation Forest
* DBSCAN
* Local Outlier Factor (LOF)

The comparison focuses on:

* Approach
* Suitable use cases
* Strengths
* Limitations

---

### Q3 — Components of Time Series

The assignment explains the major components of a time series:

* Trend
* Seasonality
* Residual
* Cyclical/irregular behavior

Examples are provided using airline passenger data.

---

### Q4 — Stationarity

This section covers:

* Definition of stationary time series
* Mean
* Variance
* Autocovariance
* Stationarity testing
* Transformation of non-stationary data
* Importance of stationarity for forecasting

---

### Q5 — Time Series Models

Comparison of:

* AR — Autoregressive
* MA — Moving Average
* ARIMA
* SARIMA
* SARIMAX

The models are compared based on their structure and applications.

---

# Part B — Practical Questions

The assignment contains **5 practical tasks**.

---

## Q6 — Time Series Decomposition

The **AirPassengers dataset** is used to:

* Load monthly airline passenger data.
* Plot the original time series.
* Decompose the series.
* Identify trend.
* Identify seasonality.
* Analyze residual components.

### Techniques Used

```text
Time Series
Trend
Seasonality
Residual
Seasonal Decomposition
```

---

## Q7 — Isolation Forest

Isolation Forest is applied to a numerical dataset to identify anomalies.

The implementation includes:

* Data preparation
* Isolation Forest model
* Anomaly prediction
* Anomaly identification
* 2D visualization of normal and anomalous observations

### Algorithm

```text
Dataset
   ↓
Data Preparation
   ↓
Isolation Forest
   ↓
Anomaly Score
   ↓
Anomaly Prediction
   ↓
Visualization
```

---

## Q8 — SARIMA Forecasting

A **SARIMA model** is trained using monthly airline passenger data.

The task includes:

* Preparing the time series.
* Training a SARIMA model.
* Forecasting the next 12 months.
* Visualizing historical and forecasted values.

### Workflow

```text
Historical Data
      ↓
Time Series Preparation
      ↓
SARIMA Model
      ↓
Model Training
      ↓
12-Month Forecast
      ↓
Visualization
```

---

## Q9 — Local Outlier Factor

The **Local Outlier Factor (LOF)** algorithm is used to detect anomalies in numerical data.

The implementation includes:

* Data preparation
* LOF model
* Outlier prediction
* Identification of anomalous observations
* Matplotlib visualization

---

## Q10 — Power Grid Monitoring

The final practical question presents a **real-time power-grid monitoring scenario**.

The scenario involves energy consumption data collected every **15 minutes**, with features such as:

* Timestamp
* Region
* Weather Conditions
* Energy Usage

The workflow discusses:

* Real-time anomaly detection
* Isolation Forest
* LOF
* DBSCAN
* Forecasting
* Abnormal spike/drop detection
* Streaming data workflow
* Model retraining
* Alert generation

### Proposed Workflow

```text
Real-Time Energy Data
        ↓
Data Validation
        ↓
Feature Engineering
        ↓
Time Series Forecasting
        ↓
Anomaly Detection
        ↓
Anomaly Score
        ↓
Threshold Check
        ↓
Alert Generation
        ↓
Monitoring Dashboard
```

---

# Technologies Used

## Programming Language

**Python 3**

## Libraries

```text
NumPy
Pandas
Matplotlib
Scikit-learn
Statsmodels
```

## Machine Learning Algorithms

```text
Isolation Forest
DBSCAN
Local Outlier Factor
```

## Time Series Models

```text
AR
MA
ARIMA
SARIMA
SARIMAX
```

---

# Dataset

The assignment primarily uses the classic **AirPassengers monthly time series dataset**.

The dataset contains monthly international airline passenger totals from **1949 to 1960**.

The dataset is used for:

* Time series visualization
* Seasonal decomposition
* Trend analysis
* Seasonality analysis
* SARIMA forecasting

Additional numerical/synthetic data is used for anomaly detection experiments.

---

# Key Concepts

## 1. Anomaly Detection

Anomaly Detection identifies observations that significantly deviate from expected behavior.

Examples include:

* Fraudulent transactions
* Network attacks
* Manufacturing defects
* Abnormal energy consumption
* Unusual financial transactions

---

## 2. Isolation Forest

Isolation Forest detects anomalies by randomly partitioning observations.

Anomalous observations are generally isolated faster because they are different from the majority of observations.

---

## 3. Local Outlier Factor

LOF identifies observations that have significantly lower local density compared with their neighboring observations.

It is particularly useful when anomalies are detected relative to their local surroundings.

---

## 4. DBSCAN

DBSCAN is a density-based clustering algorithm.

It can identify:

* Dense clusters
* Noise
* Outliers

Important parameters include:

```text
eps
min_samples
```

---

# Time Series Analysis

A time series can be analyzed through several components:

```text
Time Series
    │
    ├── Trend
    │
    ├── Seasonality
    │
    ├── Cyclical Pattern
    │
    └── Residual / Noise
```

---

# Time Series Forecasting

The assignment explores different forecasting models:

| Model   | Main Concept                       |
| ------- | ---------------------------------- |
| AR      | Uses previous values of the series |
| MA      | Uses previous forecast errors      |
| ARIMA   | Combines AR, differencing and MA   |
| SARIMA  | ARIMA + seasonal components        |
| SARIMAX | SARIMA + external variables        |

---

# Repository Structure

```text
Anomaly-Detection-Time-Series-Assignment/
│
├── Anomaly_Detection_TimeSeries_Assignment_Solution.ipynb
│
├── README.md
│
└── requirements.txt
```

---

# How to Run

## 1. Clone the Repository

```bash
git clone https://github.com/your-username/Anomaly-Detection-Time-Series-Assignment.git
```

## 2. Navigate to the Project

```bash
cd Anomaly-Detection-Time-Series-Assignment
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install them manually:

```bash
pip install numpy pandas matplotlib scikit-learn statsmodels jupyter
```

## 4. Start Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Anomaly_Detection_TimeSeries_Assignment_Solution.ipynb
```

Run the notebook cells sequentially.

---

# requirements.txt

```text
numpy
pandas
matplotlib
scikit-learn
statsmodels
jupyter
```

---

# Assignment Topics

| Question | Topic                                   |
| -------- | --------------------------------------- |
| Q1       | Anomaly Detection & Types               |
| Q2       | Isolation Forest vs DBSCAN vs LOF       |
| Q3       | Components of Time Series               |
| Q4       | Stationarity                            |
| Q5       | AR, MA, ARIMA, SARIMA & SARIMAX         |
| Q6       | AirPassengers Time Series Decomposition |
| Q7       | Isolation Forest Anomaly Detection      |
| Q8       | SARIMA Forecasting                      |
| Q9       | Local Outlier Factor                    |
| Q10      | Power Grid Monitoring Workflow          |

---

# Key Learning Outcomes

Through this assignment, I gained practical understanding of:

* Anomaly Detection
* Point Anomalies
* Contextual Anomalies
* Collective Anomalies
* Isolation Forest
* DBSCAN
* Local Outlier Factor
* Time Series Decomposition
* Trend Analysis
* Seasonality
* Stationarity
* AR
* MA
* ARIMA
* SARIMA
* SARIMAX
* Time Series Forecasting
* Real-Time Anomaly Detection
* Data Visualization

---

# Conclusion

This assignment provided hands-on experience with **Anomaly Detection and Time Series Analysis**.

Through theoretical concepts and practical implementations, I explored different anomaly detection algorithms such as **Isolation Forest, DBSCAN, and Local Outlier Factor**, along with time series decomposition and forecasting techniques.

The project also demonstrated how anomaly detection and forecasting can be combined in real-world applications such as **power-grid monitoring**, where abnormal energy consumption needs to be identified in real time.

Overall, this assignment strengthened my understanding of **Python-based anomaly detection, time series modeling, forecasting, and machine learning workflows**.

---

### Technical Skills Demonstrated

`Python` `NumPy` `Pandas` `Matplotlib` `Scikit-learn` `Statsmodels` `Machine Learning` `Anomaly Detection` `Time Series` `ARIMA` `SARIMA` `Isolation Forest` `DBSCAN` `LOF`

---

# Acknowledgement

This assignment was completed as part of the **PW Skills Data Science with GenAI / Python Machine Learning coursework**.

If you find this repository useful, feel free to ⭐ the repository.
