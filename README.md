# 🚀 InsightFlow AI

<div align="center">

### Enterprise Data Engineering & AI Analytics Platform

**Transform raw datasets into actionable business insights using AI-powered analytics.**

🌐 **Live Demo:** https://insightflow-ai-stazd6bjfvnu5uyjlvqbmv.streamlit.app/

💻 **GitHub Repository:** https://github.com/HxrshRaj/InsightFlow-AI

</div>

---

## 📖 Overview

InsightFlow AI is a modular data analytics platform designed to automate the complete workflow from raw CSV datasets to business-ready insights.

The application enables users to upload datasets, assess data quality, automatically clean the data, explore interactive dashboards, generate AI-powered business insights using Groq LLM, and export reports—all through a simple Streamlit interface.

The project follows a modular architecture, making it easy to extend with additional enterprise-grade capabilities in future versions.

---

# ✨ Features

## 📁 Dataset Upload

* Upload CSV datasets
* Instant dataset preview
* Automatic dataset profiling
* Memory usage analysis
* Data type detection

---

## ✅ Data Validation

* Missing value detection
* Duplicate record detection
* Constant column identification
* Column profiling
* Data Quality Score
* Validation recommendations

---

## 🧹 Automatic Data Cleaning

* Remove duplicate rows
* Fill missing numeric values
* Fill missing categorical values
* Optimize data types
* Before vs After comparison
* Download cleaned dataset

---

## 📊 Interactive Analytics Dashboard

* Executive KPI cards
* Summary statistics
* Correlation analysis
* Histograms
* Scatter plots
* Box plots
* Category distribution charts
* Outlier detection

---

## 🤖 AI Business Analyst

Powered by the Groq API.

Automatically generates:

* Executive Summary
* Business Insights
* Potential Risks
* Actionable Recommendations

---

## 📄 Report Export

* PDF Report
* Markdown Report
* Cleaned CSV Download

---

# 🛠️ Technology Stack

| Category          | Technologies     |
| ----------------- | ---------------- |
| Language          | Python           |
| Frontend          | Streamlit        |
| Data Processing   | Pandas, NumPy    |
| Visualization     | Plotly           |
| Machine Learning  | PyTorch, Scikit-learn (standalone `ml/` module) |
| AI                | Groq API (Llama) |
| Report Generation | FPDF2            |
| Configuration     | python-dotenv    |

---

# 🏗️ Project Architecture

```text
                CSV Upload
                     │
                     ▼
          Dataset Validation Engine
                     │
                     ▼
        Automatic Data Cleaning
                     │
                     ▼
        Analytics & Visualization
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
 Interactive Dashboard     AI Business Analyst
          │                     │
          └──────────┬──────────┘
                     ▼
              Report Generation
```

---

# 📂 Project Structure

```text
InsightFlow-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── backend/
│   ├── analytics.py
│   ├── validation.py
│   ├── cleaning.py
│   ├── ai.py
│   ├── report.py
│   └── utils.py
│
├── sample_data/
├── screenshots/
└── .gitignore
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/HxrshRaj/InsightFlow-AI.git
cd InsightFlow-AI
```

Create a virtual environment

```bash
python -m venv venv
```

Activate

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file

```env
GROQ_API_KEY=YOUR_GROQ_API_KEY
```

Run the application

```bash
streamlit run app.py
```

---


---



---

# 🧠 PyTorch Model (Standalone)

A feedforward PyTorch regressor (California Housing) with a documented training-debugging case study lives in [`ml/`](ml/) — see [`docs/pytorch-model.md`](docs/pytorch-model.md). It is not part of the Streamlit app.

---

# 🎯 Future Enhancements

* User Authentication
* SQLite-based Dataset History
* Multi-file Data Processing
* REST API Integration
* Docker Support
* Cloud Storage Integration
* Scheduled ETL Pipelines
* Apache Spark Integration
* Apache Airflow Workflow Automation

---

# 💼 Resume Highlights

* Built an AI-powered data analytics platform using Python, Streamlit, Pandas, and Plotly to automate dataset validation, preprocessing, visualization, and reporting.

* Trained and debugged a PyTorch regression model on California Housing (standalone `ml/` module): diagnosed unstable training as a feature-scaling issue and cut test RMSE from 0.755 to 0.528 (5-seed mean); see `docs/pytorch-model.md`.

* Developed modular data engineering components for data quality assessment, automated cleaning, interactive analytics, and report generation.

* Integrated Groq LLM to generate executive summaries, business insights, risk analysis, and actionable recommendations from structured datasets.

* Designed a scalable architecture that supports future enterprise integrations while maintaining a clean, modular, and deployable MVP.

---

# 🤝 Contributing

Contributions, feature suggestions, and improvements are welcome.

Feel free to fork the repository and submit a pull request.

---

# 📄 License

This project is licensed under the MIT License.

---

<div align="center">

### ⭐ If you found this project useful, consider giving it a star!

Built with ❤️ using Python, Streamlit, Plotly, Pandas, and Groq AI.

</div>

## Fairness and A/B experimentation

See [`fairness_ab/`](fairness_ab/README.md): a bias audit with two from-scratch mitigations and an A/B testing toolkit, run on UCI Adult.

**A/B results reproduced in R (tidyverse + R Markdown):** [`fairness_ab/r/ab_reproduction.md`](fairness_ab/r/ab_reproduction.md) re-implements the toolkit's z-test, confidence interval, sample sizes, model accuracies, McNemar test, paired bootstrap and peeking simulation in R, and checks each number against the Python results. **20 of 20 checks match:** the deterministic numbers agree to about 1e-12, and the bootstrap and simulation numbers agree within their stated Monte Carlo tolerance. The rendered report is the output of a CI run (`fairness-ab` workflow, R 4.6.2), and the render fails on any mismatch.

## BI dashboard (MicroLearn product analytics, simulated data)

A Data Studio (formerly Looker Studio, free) dashboard built on the MicroLearn product-analytics extracts ([data](https://github.com/HxrshRaj/microlearn/tree/main/analysis/data/bi), [build guide](https://github.com/HxrshRaj/microlearn/blob/main/docs/analytics/bi-dashboard.md)). **The data is SIMULATED** (600 synthetic learners). **Dashboard (view-only): [MicroLearn, SIMULATED data in Data Studio](https://datastudio.google.com/reporting/84d631ef-d9de-42a6-86a0-391ad86893ba).** The funnel (500 / 493 / 476 / 98), day-1 retention (0.32), weekly cohort heatmap and XP-rule A/B averages (6.21 vs 5.36) shown there were checked against the CSVs.

See also [`unsup_loss/`](unsup_loss/README.md): PCA, k-means with stability checks, autoencoder vs IsolationForest anomaly detection, and a PyTorch loss-function comparison.

## Explainability and uncertainty

See [`xai_uncertainty/`](xai_uncertainty/README.md), an installable module run on the same UCI Adult splits as
`fairness_ab/`:
- **SHAP (Tree and Kernel), LIME and Integrated Gradients (Captum)**, compared on GBM and a PyTorch MLP. SHAP and IG
  agree (Spearman 0.98) but LIME does not (0.55-0.58 on the same model). Through Tree SHAP, 62% of the GBM's
  female-male gap in predicted log-odds (1.12 of 1.81) comes from marital status, a sex proxy.
- **Deep ensemble, MC dropout and split-conformal prediction**: ECE < 0.01 for all models, 90.3% conformal coverage
  at a 90% target, and entropy flags errors with AUROC 0.84-0.86. Coverage is 88% for men and 95% for women.
- **TabPFN v2 baseline**: with 3,000 training rows it matches GBM and the MLP on accuracy and is better calibrated, but
  GBM trained on the full split is 1.9 points more accurate.

## Fraud, credit risk and drift

See [`fraud_risk/`](fraud_risk/README.md): card-fraud models with a time-based split, PR-AUC, cost-based thresholds, calibration and SHAP reason
codes; GBM vs GCN vs GraphSAGE on the Elliptic Bitcoin graph; a credit scorecard with group fairness checks; and a PSI drift monitor.

- **Card fraud (ULB):** gradient boosting reaches PR-AUC 0.799 ± 0.007, against 0.695 for logistic regression. Class weights, undersampling and focal
  loss did not beat leaving the imbalance alone.
- **Graph (Elliptic):** neighbour averages lift the boosted trees from F1 0.724 to 0.769, but neither GNN beat a plain neural network, and every
  model fails after a dark market closes at step 43. The PSI monitor did not detect that failure.
- **Credit (German Credit):** good applicants aged 25 or under are approved less often (gap −0.118 ± 0.097), and per-group thresholds did not fix it
  reliably. See the [responsible-AI note](fraud_risk/RESPONSIBLE_AI.md).
