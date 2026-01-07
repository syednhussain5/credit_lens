"""
Credit Risk ML Project - Model Training
Trains Logistic Regression model for credit risk prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score
)
import pickle

class CreditRiskModel:
    """Logistic Regression for credit risk assessment"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.performance = {}
        self.confusion_matrix = None
        self.profit_analysis = {}
        
    def prepare_data(self, df, test_size=0.25):
        """Split and scale data"""
        selected_features = [
            'payment_to_income_ratio', 'loan_to_income_ratio',
            'employment_stability_score', 'total_risk_flags',
            'residual_income', 'credit_behavior_score',
            'credit_score', 'dti', 'revol_util', 'interest_rate',
            'loan_amount', 'annual_income', 'term',
            'delinq_2yrs', 'inq_last_6mths', 'open_acc', 'high_utilization'
        ]
        
        onehot_features = [col for col in df.columns if any(
            col.startswith(prefix) for prefix in 
            ['home_ownership_', 'loan_purpose_', 'grade_']
        )]
        
        all_features = selected_features + onehot_features
        available_features = [f for f in all_features if f in df.columns]
        
        X = df[available_features].fillna(df[available_features].median())
        y = df['loan_status']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        self.scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        self.feature_names = available_features
        
        print(f"Train: {len(X_train)} samples ({y_train.mean():.1%} default)")
        print(f"Test:  {len(X_test)} samples ({y_test.mean():.1%} default)")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train(self, X_train, y_train):
        """Train logistic regression"""
        self.model = LogisticRegression(
            class_weight='balanced',
            C=1.0,
            max_iter=1000,
            random_state=42,
            solver='lbfgs'
        )
        
        self.model.fit(X_train, y_train)
        
        train_pred = self.model.predict(X_train)
        train_proba = self.model.predict_proba(X_train)[:, 1]
        
        print(f"\nTraining Accuracy: {accuracy_score(y_train, train_pred):.4f}")
        print(f"Training ROC-AUC:  {roc_auc_score(y_train, train_proba):.4f}")
        
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='roc_auc')
        print(f"Cross-val ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return self.model
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        self.performance = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        print("\nTest Performance:")
        for metric, value in self.performance.items():
            print(f"  {metric.capitalize():10s}: {value:.4f}")
        
        cm = confusion_matrix(y_test, y_pred)
        self.confusion_matrix = cm
        
        print(f"\nConfusion Matrix:")
        print(f"              Predicted")
        print(f"              Paid  Default")
        print(f"Actual Paid   {cm[0,0]:4d}  {cm[0,1]:4d}")
        print(f"Actual Default{cm[1,0]:4d}  {cm[1,1]:4d}")
        
        # Calculate business impact
        avg_loan = 15000
        profit_per_good = 2000
        loss_per_bad = -15000
        
        tn_revenue = cm[0,0] * profit_per_good
        fn_losses = cm[1,0] * loss_per_bad
        total_profit = tn_revenue + fn_losses
        
        self.profit_analysis = {
            'total_profit': total_profit,
            'tn_revenue': tn_revenue,
            'fn_losses': fn_losses
        }
        
        print(f"\nBusiness Impact:")
        print(f"  Revenue (good loans):  ${tn_revenue:,.0f}")
        print(f"  Losses (bad loans):    ${fn_losses:,.0f}")
        print(f"  Net Profit:            ${total_profit:,.0f}")
        
        return self.performance, y_pred, y_pred_proba
    
    def get_feature_importance(self, top_n=15):
        """Get feature coefficients"""
        coefficients = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': self.model.coef_[0]
        })
        
        coefficients['abs_coefficient'] = coefficients['coefficient'].abs()
        coefficients = coefficients.sort_values('abs_coefficient', ascending=False)
        
        print(f"\nTop {top_n} Features:")
        for _, row in coefficients.head(top_n).iterrows():
            impact = "↑ Risk" if row['coefficient'] > 0 else "↓ Risk"
            print(f"  {row['feature']:35s} {row['coefficient']:>8.4f}  {impact}")
        
        return coefficients
    
    def save_model(self, filename='models/3_credit_model.pkl'):
        """Save trained model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'performance': self.performance
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nSaved: {filename}")

def create_visualizations(model, X_test, y_test, y_pred_proba, output='outputs/3_model_performance.png'):
    """Create model performance visualizations"""
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35, 
                          left=0.10, right=0.96, top=0.95, bottom=0.04)
    
    # ROC Curve
    ax1 = fig.add_subplot(gs[0, 0])
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'Model (AUC={auc:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', label='Random')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    ax2 = fig.add_subplot(gs[0, 1])
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    ax2.plot(recall, precision, 'r-', linewidth=2)
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Confusion Matrix
    ax3 = fig.add_subplot(gs[0, 2])
    cm = model.confusion_matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
                xticklabels=['Paid', 'Default'],
                yticklabels=['Paid', 'Default'])
    ax3.set_ylabel('Actual')
    ax3.set_xlabel('Predicted')
    ax3.set_title('Confusion Matrix', fontweight='bold')
    
    # Feature Coefficients
    ax4 = fig.add_subplot(gs[1:, 0])
    coefficients = pd.DataFrame({
        'feature': model.feature_names,
        'coefficient': model.model.coef_[0]
    }).sort_values('coefficient')
    
    top_features = pd.concat([coefficients.head(8), coefficients.tail(8)])
    
    def truncate_name(name, max_len=30):
        return name if len(name) <= max_len else name[:max_len-3] + '...'
    
    display_names = [truncate_name(name) for name in top_features['feature']]
    colors = ['red' if x > 0 else 'green' for x in top_features['coefficient']]
    
    ax4.barh(range(len(top_features)), top_features['coefficient'], color=colors, alpha=0.7)
    ax4.set_yticks(range(len(top_features)))
    ax4.set_yticklabels(display_names, fontsize=8)
    ax4.set_xlabel('Coefficient Value', fontsize=10)
    ax4.set_title('Feature Coefficients\n(Red=Risk, Green=Protection)', 
                  fontweight='bold', fontsize=11, pad=10)
    ax4.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax4.grid(True, alpha=0.3, axis='x')
    
    # Prediction Distribution
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.6, label='Paid', color='blue')
    ax5.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.6, label='Default', color='red')
    ax5.axvline(x=0.5, color='black', linestyle='--', label='Threshold=0.5')
    ax5.set_xlabel('Predicted Default Probability')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Prediction Distribution', fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Threshold Analysis
    ax6 = fig.add_subplot(gs[1, 2])
    thresholds = np.linspace(0.2, 0.8, 50)
    precisions, recalls, f1s = [], [], []
    
    for thresh in thresholds:
        y_pred_t = (y_pred_proba >= thresh).astype(int)
        precisions.append(precision_score(y_test, y_pred_t))
        recalls.append(recall_score(y_test, y_pred_t))
        f1s.append(f1_score(y_test, y_pred_t))
    
    ax6.plot(thresholds, precisions, label='Precision', linewidth=2)
    ax6.plot(thresholds, recalls, label='Recall', linewidth=2)
    ax6.plot(thresholds, f1s, label='F1-Score', linewidth=2)
    ax6.axvline(x=0.5, color='black', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Decision Threshold')
    ax6.set_ylabel('Score')
    ax6.set_title('Threshold vs Metrics', fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # Business Impact
    ax7 = fig.add_subplot(gs[2, 1])
    profit = model.profit_analysis
    categories = ['Revenue\n(Good\nApproved)', 'Losses\n(Bad\nApproved)']
    values = [profit['tn_revenue'], profit['fn_losses']]
    colors_profit = ['green', 'red']
    
    bars = ax7.bar(categories, values, color=colors_profit, alpha=0.7)
    ax7.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax7.set_ylabel('Dollar Amount ($)', fontsize=9)
    ax7.set_title(f"Business Impact\nNet: ${profit['total_profit']:,.0f}", fontweight='bold', fontsize=10)
    ax7.tick_params(axis='x', rotation=0, labelsize=7)
    ax7.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M' if abs(x) >= 1e6 else f'${x/1e3:.0f}K'))
    
    for bar in bars:
        height = bar.get_height()
        label_text = f'${abs(height)/1e3:.0f}K' if abs(height) >= 1e3 else f'${abs(height):.0f}'
        ax7.text(bar.get_x() + bar.get_width()/2., height,
                label_text, ha='center', va='bottom' if height > 0 else 'top',
                fontsize=7)
    
    # Performance Summary
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')
    
    perf_text = f"""MODEL PERFORMANCE
═══════════════════
Accuracy:    {model.performance['accuracy']:.3f}
Precision:   {model.performance['precision']:.3f}
Recall:      {model.performance['recall']:.3f}
F1-Score:    {model.performance['f1']:.3f}
ROC-AUC:     {model.performance['roc_auc']:.3f}

BUSINESS IMPACT
═══════════════════
Net Profit:
${model.profit_analysis['total_profit']:,.0f}
""" 
    plt.suptitle('Credit Risk Model Performance', fontsize=18, fontweight='bold', y=0.99)
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"Saved: {output}")
    plt.close()

if __name__ == "__main__":
    df = pd.read_csv('data/2_loan_data_processed.csv')
    
    model = CreditRiskModel()
    X_train, X_test, y_train, y_test = model.prepare_data(df)
    
    model.train(X_train, y_train)
    coefficients = model.get_feature_importance()
    performance, y_pred, y_pred_proba = model.evaluate(X_test, y_test)
    
    create_visualizations(model, X_test, y_test, y_pred_proba)
    model.save_model()