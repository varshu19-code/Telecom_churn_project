Telecom Customer Churn Intelligence Engine

Executive Summary

This project addresses the critical business challenge of customer retention in the telecommunications industry. By leveraging behavioral data—including call duration, service complaints, and recharge patterns—we built a predictive engine that identifies high-risk customers before they churn.

Note: The model is powered by XGBoost and made transparent through SHAP, ensuring that every risk prediction is explainable and actionable.

Business Impact

Proactive Retention: Empowers marketing teams to move from reactive to proactive campaigns.

Explainability: Replaces "Black Box" predictions with tangible risk factors (Tenure, Contract, Usage).

Segmented Strategy: Categorizes users into Loyal, At-Risk, and Dormant segments for precision marketing.

Technical Stack

Category

Technology

Data

SQL (Aggregation), Pandas (Processing)

ML Model

XGBoost (Classification)

Explainability

SHAP (Feature Importance)

Interface

Streamlit (Interactive Dashboard)

Project Structure

telecom-churn-analysis/
├── data/               # Raw and processed datasets
├── models/             # Trained production_model.pkl
├── notebooks/          # Exploratory Data Analysis & Modeling
├── src/                # app.py (Streamlit UI source code)
├── reports/            # churn_recommendations.pptx
└── requirements.txt    # Project dependencies


Key Recommendations

Contractual Vulnerability: Month-to-month subscribers represent the highest churn risk.

Action: Launch a tiered loyalty program to incentivize 1-year contract conversions.

Usage Analytics: Customers with low recharge frequency and high complaint volume are 3x more likely to churn.

Action: Trigger automated proactive support outreach when a usage dip is detected.

The "New Customer" Window: The first 90 days are the highest churn period.

Action: Implement a high-touch onboarding experience for new activations.

How to Run

Clone the repository:


Install dependencies:

pip install -r requirements.txt


Launch the Intelligence Engine:

streamlit run src/app.py


Created for the Telecom Analytics Initiative. Professional Implementation by Varsha J R.