# 🏦 Bank Customer Churn — Analysis, ML & Interactive Dashboard

An end-to-end churn project built with **Python, pandas, scikit-learn and Streamlit** as a lightweight alternative to Power BI: from data cleaning and EDA, through model comparison, to a local web dashboard with a live risk simulator.

![Overview](images/overview.png)

## 🎯 Business question
*Which customers are about to leave the bank, why, and what does it cost us?*

## 📊 Key findings (EDA)
| # | Finding |
|---|---|
| 1 | Overall churn rate: **20.4%** |
| 2 | Inactive customers churn **~2× more** (27% vs 14%) |
| 3 | Riskiest age group: **51–60** (56% churn); largest absolute loss: **41–50** (788 customers) |
| 4 | Customers with **3–4 products** churn at **83–100%** (small group, 326 customers) |
| 5 | **Inactive 61+ customers churn at 82%, active ones at only 11%** (strong age × activity interaction) |
| 6 | Customers with a balance churn more (24% vs 14%); the gap persists after excluding Germany (19% vs 14%) |
| ⚠️ | Germany shows 32% churn but has **no zero-balance customers** in the data, so part of the gap may come from how the data was collected |

## 🤖 Models
Stratified 80/20 split · cost assumption: lost customer = 1000 AZN, retention offer = 100 AZN

| Model | Recall | Precision | Total cost (AZN) |
|---|---|---|---|
| Baseline (predict "stays" for everyone) | 0% | – | 407,000 |
| Logistic Regression | 18% | 59% | 344,700 |
| Logistic Regression (balanced) | 70% | 37% | 198,800 |
| Decision Tree (depth=3, balanced) | 65% | 46% | 201,000 |
| **Random Forest (balanced)** | **73%** | **52%** | **166,200** |

**Random Forest cuts the cost by 240,800 AZN vs. the baseline** and improves both recall and precision over Logistic Regression.

Lessons that shaped the modelling:
- **Accuracy is misleading** with class imbalance: the do-nothing baseline already scores 79.6%.
- An unrestricted Decision Tree **overfits** (100% train vs 78.6% test). Limiting depth fixes it.
- `NumOfProducts` has a correlation of only −0.05 with churn, yet it is the **2nd most important feature** in Random Forest. The relationship is non-linear, so features are **not dropped based on correlation**.

![Models](images/models.png)

## 🖥️ Dashboard pages
| Page | Description |
|---|---|
| 📊 Overview | KPI cards, churn map of Europe, age curve, riskiest segments |
| 🔍 Segment analysis | Pick any two variables → churn heatmap with group sizes |
| ⚠️ Risk list | Current customers ranked by churn probability, CSV export |
| 🧪 What-if simulator | Change a customer profile and see the churn probability update live |
| 🤖 Model | Model comparison by business cost, feature importance |

![What-if](images/what_if.png)

## 🚀 Run locally
```bash
git clone https://github.com/<your-username>/bank-churn-analytics.git
cd bank-churn-analytics
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Structure
```
├── app.py                  # Streamlit dashboard
├── churn_analysis.ipynb    # cleaning, EDA, modelling
├── churn2.csv              # dataset (Kaggle: Bank Customer Churn)
├── churn_model.pkl         # trained Random Forest
├── model_columns.pkl       # feature order expected by the model
├── requirements.txt
└── .streamlit/config.toml  # theme
```

## ⚠️ Limitations
- `EstimatedSalary` is uniformly distributed, which suggests it is synthetic; its feature importance is likely inflated.
- Risk scores on the dashboard are computed for all customers, including training data, so they are slightly optimistic for those rows.
- Cost figures rely on a simplified assumption (every contacted churner is retained).

## 🛣️ Next steps
XGBoost and KNN comparison · cross-validation · cost-optimal threshold · permutation importance
