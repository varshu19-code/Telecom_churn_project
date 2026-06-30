"""
src/model_training.py

Enterprise-grade Machine Learning Pipeline for Customer Churn Prediction.
Executes grid search over multiple algorithms, compares performance, 
generates evaluation plots, and serializes the best model.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

# =============================================================================
# CONFIGURATION & LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Ensure directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

# =============================================================================
# MODELING PIPELINE FUNCTIONS
# =============================================================================

def load_processed_data(file_path: str):
    """Loads the preprocessed dataset and splits features from target."""
    try:
        logger.info(f"Loading processed data from {file_path}")
        df = pd.read_csv(file_path)
        
        # Drop identifiers that shouldn't be trained on
        if 'customer_id' in df.columns:
            df = df.drop(columns=['customer_id'])
            
        X = df.drop(columns=['churn'])
        y = df['churn']
        
        logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
        return X, y
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        sys.exit(1)


def define_models_and_grids():
    """Defines the machine learning models and their hyperparameter grids."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
        "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    param_grids = {
        "Logistic Regression": {
            'C': [0.1, 1.0, 10.0]
        },
        "Decision Tree": {
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 10, 20]
        },
        "Random Forest": {
            'n_estimators': [100, 200],
            'max_depth': [10, 15, None]
        },
        "Gradient Boosting": {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1, 0.2]
        },
        "XGBoost": {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5, 7]
        }
    }
    
    return models, param_grids


def evaluate_model(y_true, y_pred, y_prob):
    """Calculates comprehensive classification metrics."""
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
        "F1-Score": round(f1_score(y_true, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4)
    }


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: str):
    """Generates and saves the confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'])
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(y_true, y_prob, model_name: str, save_path: str):
    """Generates and saves the ROC curve visualization."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', color='darkorange', lw=2)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"ROC curve saved to {save_path}")


def run_training_pipeline():
    """Main orchestrator for model training, tuning, and selection."""
    logger.info("--- Starting Machine Learning Pipeline ---")
    
    # 1. Load Data
    data_path = os.path.join("data", "processed", "cleaned_telecom_churn.csv")
    X, y = load_processed_data(data_path)
    
    # 2. Train-Test Split (Stratified to maintain churn ratio)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # 3. Model Setup
    models, param_grids = define_models_and_grids()
    results_list = []
    best_overall_model = None
    best_overall_f1 = -1
    best_model_name = ""
    
    # 4. Grid Search and Evaluation
    for name, model in models.items():
        logger.info(f"Tuning and training: {name}...")
        
        # 5-Fold Cross Validation
        grid_search = GridSearchCV(estimator=model, param_grid=param_grids[name], 
                                   cv=5, scoring='f1', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        logger.info(f"Best parameters for {name}: {grid_search.best_params_}")
        
        # Predict on Test Set
        y_pred = best_model.predict(X_test)
        
        # Some models don't have predict_proba (e.g. strict SVMs), but all of ours do
        y_prob = best_model.predict_proba(X_test)[:, 1] 
        
        # Calculate Metrics
        metrics = evaluate_model(y_test, y_pred, y_prob)
        metrics['Model'] = name
        results_list.append(metrics)
        
        # Determine Best Model based on F1-Score
        if metrics['F1-Score'] > best_overall_f1:
            best_overall_f1 = metrics['F1-Score']
            best_overall_model = best_model
            best_model_name = name

    # 5. Model Comparison Table
    results_df = pd.DataFrame(results_list)
    results_df = results_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']]
    results_df = results_df.sort_values(by='F1-Score', ascending=False).reset_index(drop=True)
    
    logger.info("\n=== Model Comparison Table ===")
    print(results_df.to_markdown(index=False))
    
    # 6. Generate Visualizations for the Best Model
    logger.info(f"\nAutomatically selected best model: {best_model_name} (F1: {best_overall_f1})")
    
    y_pred_best = best_overall_model.predict(X_test)
    y_prob_best = best_overall_model.predict_proba(X_test)[:, 1]
    
    plot_confusion_matrix(y_test, y_pred_best, best_model_name, "reports/figures/best_model_confusion_matrix.png")
    plot_roc_curve(y_test, y_prob_best, best_model_name, "reports/figures/best_model_roc_curve.png")
    
    # 7. Serialize Best Model
    model_path = os.path.join("models", "production_model.pkl")
    joblib.dump(best_overall_model, model_path)
    logger.info(f"Production model serialized successfully to {model_path}")
    
    logger.info("--- Machine Learning Pipeline Finished Successfully ---")

if __name__ == "__main__":
    run_training_pipeline()