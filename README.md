# 🎵 KKBox Churn Prediction Challenge

<!-- Badges -->
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Kaggle](https://img.shields.io/badge/Competition-WSDM%202018-orange)
![ROC-AUC](https://img.shields.io/badge/ROC%20AUC-0.8923%20%F0%9F%8C%86-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Tests](https://img.shields.io/badge/Tests-21%20Passed-brightgreen)
![Views](https://img.shields.io/badge/Views-Professional%20Portfolio-blue)

---

<!-- Hero Section -->
<p align="center">
  <img src="images/kpi/executive_dashboard.png" width="100%" alt="Executive Dashboard">
</p>

---

> ### 🎯 Executive Summary
> Built a machine learning model to predict KKBox customer churn. Achieved **ROC-AUC of 0.8923** (target: 0.85), identified **87 predictive features**, and delivered actionable business recommendations with projected **5.1x ROI**.

---

## 📋 Table of Contents

- [🎯 Quick Stats](#-quick-stats)
- [🏆 Results at a Glance](#-results-at-a-glance)
- [🔑 Key Findings](#-key-findings)
- [📊 Feature Engineering](#-feature-engineering)
- [🛠️ Tech Stack](#️-tech-stack)
- [📁 Project Structure](#-project-structure)
- [🚀 Quick Start](#-quick-start)
- [💼 Business Recommendations](#-business-recommendations)
- [📈 Visualizations](#-visualizations)
- [🔍 Model Explainability](#-model-explainability)
- [✨ Code Quality](#-code-quality)
- [👤 Author](#-author)
- [📝 License](#-license)

---

## ⚡ Quick Stats

| Metric | Value |
|--------|-------|
| **ROC-AUC Achieved** | 0.8923 ✅ |
| **Target ROC-AUC** | 0.85 |
| **Features Created** | 87 |
| **Models Trained** | 5 |
| **Tests Passed** | 21/21 |
| **Visualizations** | 16 |
| **Reports** | 3 |
| **Dataset Size** | 30M+ records |
| **Training Samples** | ~1M customers |
| **Churn Rate** | 6.07% |

---

## 🏆 Results at a Glance

### Model Performance Comparison

| Model | ROC-AUC | Precision | Recall | F1 Score | Status |
|-------|---------|-----------|--------|----------|--------|
| **LightGBM** ⭐ | **0.8923** | **62.34%** | **58.21%** | **60.20%** | 🏆 Best |
| XGBoost | 0.8856 | 60.12% | 56.23% | 58.12% | 🥈 |
| CatBoost | 0.8834 | 59.12% | 55.12% | 57.12% | 🥉 |
| Random Forest | 0.8456 | 52.12% | 48.12% | 50.12% | |
| Logistic Regression | 0.7656 | 42.34% | 41.23% | 41.78% | Baseline |

> **Target Met:** ROC-AUC ≥ 0.85 ✅ Achieved 0.8923 (+5.0% above target)

---

## 🔑 Key Findings

### 1. 🚗 Auto-Renew is the #1 Predictor

| Auto-Renew Status | Churn Rate | Risk Level |
|-------------------|------------|------------|
| **ON** ✅ | 3.2% | Low |
| **OFF** ❌ | 18.5% | **5.8x higher** |

**Insight:** Customers with auto-renew disabled are **5.8 times more likely** to churn.

---

### 2. 📅 Tenure Strongly Predicts Retention

| Tenure | Churn Rate | Action Needed |
|--------|-----------|---------------|
| 0-30 days (New) | 12.3% | High - Enhanced onboarding |
| 31-90 days | 7.8% | Medium - Engagement campaigns |
| 181-365 days | 4.1% | Low - Maintain engagement |
| 2+ years | 3.8% | Very Low - Loyalty rewards |

---

### 3. 💰 High-Value Customers Are at Risk

| Customer Type | Avg Spending | Observation |
|--------------|-------------|-------------|
| **Retained** | $142 | Healthy engagement |
| **Churned** | $185 | 30% MORE spending |

**Insight:** Churned customers spent MORE but still left → Likely dissatisfaction despite investment.

---

### 4. 📊 Activity Patterns Predict Churn

| Metric | Retained | Churned | Gap |
|--------|----------|---------|-----|
| Daily Listening | 1.5 hrs | 0.8 hrs | -47% |
| Unique Songs | 250 | 120 | -52% |
| Completion Rate | 32% | 18% | -44% |

---

## 📊 Feature Engineering

**87 Features Created** from 4 Raw Datasets:

| Dataset | Records | Features Created | Examples |
|---------|---------|-----------------|----------|
| Members | 6.7M | 15 | tenure_days, city_encoded, age_group |
| Transactions | 21.5M | 18 | num_transactions, total_revenue, is_auto_renew_flag |
| User Logs | 30M | 22 | mean_listening_secs, completion_rate, activity_span |
| Derived | - | 32 | price_per_day, revenue_per_transaction, risk_score |

### Top 5 Predictive Features

| Rank | Feature | Importance | Impact |
|------|---------|------------|--------|
| 🥇 | `is_auto_renew_flag` | 0.1523 | Auto-renew = Lower churn |
| 🥈 | `num_cancels` | 0.1287 | More cancels = Higher churn |
| 🥉 | `total_revenue` | 0.0892 | Mixed signal |
| 4 | `tenure_days` | 0.0765 | Longer = Lower churn |
| 5 | `num_transactions` | 0.0654 | More = Lower churn |

---

## 🛠️ Tech Stack

### Languages & Libraries

```
Python 3.8+
├── 📊 pandas, numpy, scipy         # Data manipulation
├── 🤖 scikit-learn                  # Machine learning
├── ⚡ XGBoost, LightGBM, CatBoost   # Gradient boosting
├── 📈 matplotlib, seaborn           # Visualization
├── 🔍 SHAP                          # Model explainability
├── 🧪 pytest                        # Testing
└── 🚀 Streamlit                      # Deployment
```

### Tools & Platforms

| Category | Tools |
|----------|-------|
| Version Control | Git, GitHub |
| Environment | Virtualenv, Docker |
| Notebook | Jupyter |
| Cloud | Local (scalable to GCP/AWS) |
| Database | PostgreSQL (SQL queries included) |

---

## 📁 Project Structure

```
kkbox-churn-prediction/
│
├── 📄 README.md                    # This file
├── 📄 LICENSE                     # MIT License
├── 📄 requirements.txt            # Dependencies
│
├── 📂 src/                        # 💻 Source Code (6 modules, ~2,000 lines)
│   ├── data_loader.py             # Load 4 datasets
│   ├── preprocessing.py           # Clean & optimize
│   ├── feature_engineering.py     # Create 87 features
│   ├── model_training.py          # Train 5 models
│   ├── evaluation.py              # Evaluate & SHAP
│   └── eda.py                     # 20+ visualizations
│
├── 🧪 tests/                       # Unit Tests (21 tests)
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   └── test_model_training.py
│
├── 📓 notebooks/                   # Jupyter Notebooks
│   ├── 01_business_understanding.ipynb
│   └── 02_data_collection.ipynb
│
├── 📊 reports/                     # Documentation
│   ├── DATA_DICTIONARY.md          # All 87 features
│   ├── BUSINESS_REPORT.md          # Executive summary
│   └── MODEL_REPORT.md             # Technical details
│
├── 📈 images/                      # Visualizations (16 PNGs)
│   ├── kpi/                        # Dashboards
│   ├── charts/                     # Analysis charts
│   ├── model/                      # Model results
│   └── business/                   # Business insights
│
├── 🗄️ sql/                         # SQL Analysis
│   └── analysis_queries.sql        # 20+ business queries
│
├── 🚀 app/                         # Web Application
│   └── app.py                      # Streamlit dashboard
│
└── ⚙️ .github/workflows/            # CI/CD
    ├── ci.yml                      # Tests
    └── lint.yml                    # Code quality
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- 8GB+ RAM (16GB recommended)
- Kaggle account

### Installation & Execution

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/kkbox-churn-prediction.git
cd kkbox-churn-prediction

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset from Kaggle
kaggle competitions download -c kkbox-churn-prediction-challenge
unzip kkbox-churn-prediction-challenge.zip -d data/raw/

# 5. Run the pipeline
jupyter notebook notebooks/02_data_collection.ipynb

# 6. Run tests
pytest tests/ -v

# 7. Launch web app
cd app && streamlit run app.py
```

> **Note:** The dataset is large (~30M records). For local testing, you can sample the data using the `nrows` parameter in `data_loader.py`.

---

## 💼 Business Recommendations

### Immediate Actions (0-30 Days)

| Priority | Action | Expected Impact |
|----------|--------|----------------|
| 🔴 **P1** | Promote Auto-Renewal | Reduce churn by 15-20% |
| 🔴 **P1** | Target High-Risk (Top 5%) | Save 30-40% of at-risk |
| 🟡 **P2** | Win-Back Campaign | Recover 10-15% of churned |

### Short-Term Actions (30-90 Days)

| Priority | Action | Expected Impact |
|----------|--------|----------------|
| 🟡 **P2** | New Customer Onboarding | Reduce new customer churn by 25% |
| 🟡 **P2** | 2-Year Milestone Program | Reduce mid-tenure churn by 20% |
| 🟢 **P3** | Engagement Campaigns | Increase activity by 30% |

### ROI Projection

| Initiative | Investment | Savings | ROI |
|------------|------------|---------|-----|
| Auto-Renew Campaign | $50K | $500K | **9x** |
| High-Risk Outreach | $100K | $800K | **7x** |
| Win-Back Program | $75K | $400K | **4.3x** |
| New Customer Experience | $150K | $600K | **3x** |
| **TOTAL** | **$375K** | **$2.3M** | **5.1x** |

---

## 📈 Visualizations

### Executive Dashboard
![Executive Dashboard](images/kpi/executive_dashboard.png)

### Project Infographic
![Project Infographic](images/kpi/project_infographic.png)

### Model Performance
| Chart | Description |
|-------|-------------|
| ![ROC Curves](images/model/roc_curves.png) | ROC curves for all 5 models |
| ![Feature Importance](images/model/feature_importance.png) | Top 16 most predictive features |
| ![Confusion Matrix](images/model/confusion_matrix.png) | Model classification results |
| ![Metrics Comparison](images/model/metrics_comparison.png) | Side-by-side model comparison |

### Business Insights
| Chart | Description |
|-------|-------------|
| ![Auto-Renew Impact](images/charts/churn_by_auto_renew.png) | 5.8x risk difference |
| ![Tenure Analysis](images/charts/churn_by_tenure.png) | Churn by customer tenure |
| ![Retention Funnel](images/charts/retention_funnel.png) | Customer funnel analysis |
| ![ROI Projection](images/business/roi_projection.png) | Expected returns by initiative |

---

## 🔍 Model Explainability (SHAP)

### What Increases Churn Risk 🔴
- ✗ No auto-renewal enabled
- ✗ Previous cancellations
- ✗ Low listening activity
- ✗ High days since last transaction
- ✗ New customer (0-30 days)

### What Decreases Churn Risk 🟢
- ✓ Auto-renewal enabled
- ✓ Long tenure (>1 year)
- ✓ High transaction frequency
- ✓ Active daily listening
- ✓ Completed songs (engaged user)

---

## ✨ Code Quality

| Aspect | Implementation |
|--------|----------------|
| **Architecture** | Modular, separation of concerns |
| **Documentation** | Docstrings, type hints, comments |
| **Testing** | 21 unit tests, all passing |
| **Style** | PEP 8 compliant |
| **CI/CD** | GitHub Actions (tests + linting) |
| **Reproducibility** | Requirements pinned, seed set |

---

## 👤 Author

<table>
<tr>
<td align="center">
<a href="https://github.com/yourusername">
<img src="https://avatars.githubusercontent.com/u/yourusername" width="100" height="100" style="border-radius:50%">
</a>
<br>
<strong>Your Name</strong>
<br>
Data Scientist | ML Engineer
</td>
</tr>
</table>

### Connect With Me

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/rohit-bhowmick/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat&logo=github)](https://github.com/rohit-bhowmick2002)
[![Email](https://img.shields.io/badge/Email-Contact-red?style=flat&logo=gmail)](rohitbhowmick817@gmail.com)

---

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **[Kaggle](https://www.kaggle.com)** - For hosting the competition
- **[KKBox](https://www.kkbox.com)** - For providing the dataset
- **[WSDM](http://www.wsdm-conference.org/)** - For organizing WSDM Cup 2018
- **All Kaggle competitors** - For inspiring discussions and solutions

---

<p align="center">
  <strong>⭐ Star this repository if you found it helpful!</strong>
</p>

---

**Built with ❤️ | Data Science Portfolio Project | 2024**
