"""
Credit Risk ML Project - Feature Engineering
Creates 8 core credit risk features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class CreditFeatures:
    """Engineer credit-specific features"""
    
    def __init__(self, df):
        self.df = df.copy()
        
    def create_all_features(self):
        """Create all 8 core features"""
        self._payment_features()
        self._utilization_features()
        self._capacity_features()
        self._stability_features()
        self._risk_indicators()
        self._composite_score()
        
        return self.df
    
    def _payment_features(self):
        """Payment-to-Income Ratio"""
        r = (self.df['interest_rate'] / 100) / 12
        n = self.df['term']
        
        self.df['monthly_payment'] = self.df['loan_amount'] * (
            r * (1 + r)**n
        ) / ((1 + r)**n - 1)
        
        self.df['payment_to_income_ratio'] = (
            self.df['monthly_payment'] / (self.df['annual_income'] / 12)
        ) * 100
    
    def _utilization_features(self):
        """Credit utilization analysis"""
        self.df['high_utilization'] = (self.df['revol_util'] > 75).astype(int)
    
    def _capacity_features(self):
        """Loan-to-Income and residual income"""
        self.df['loan_to_income_ratio'] = (
            self.df['loan_amount'] / self.df['annual_income']
        ) * 100
        
        monthly_income = self.df['annual_income'] / 12
        existing_debt = monthly_income * (self.df['dti'] / 100)
        
        self.df['residual_income'] = (
            monthly_income - existing_debt - self.df['monthly_payment']
        )
    
    def _stability_features(self):
        """Employment stability score"""
        def stability_score(years):
            if years < 3:
                return 25
            elif years < 6:
                return 50
            elif years < 10:
                return 75
            else:
                return 100
        
        self.df['employment_stability_score'] = (
            self.df['employment_length'].apply(stability_score)
        )
    
    def _risk_indicators(self):
        """Total risk flags"""
        self.df['flag_high_dti'] = (self.df['dti'] > 40).astype(int)
        self.df['flag_low_credit'] = (self.df['credit_score'] < 650).astype(int)
        self.df['flag_delinquencies'] = (self.df['delinq_2yrs'] > 0).astype(int)
        self.df['flag_inquiries'] = (self.df['inq_last_6mths'] > 3).astype(int)
        self.df['flag_high_util'] = (self.df['revol_util'] > 80).astype(int)
        
        flag_cols = [col for col in self.df.columns if col.startswith('flag_')]
        self.df['total_risk_flags'] = self.df[flag_cols].sum(axis=1)
    
    def _composite_score(self):
        """Credit behavior composite score"""
        credit_component = (self.df['credit_score'] / 850) * 100 * 0.40
        dti_component = ((45 - self.df['dti']) / 45) * 100 * 0.30
        delinq_component = ((3 - self.df['delinq_2yrs'].clip(0, 3)) / 3) * 100 * 0.20
        inquiry_component = ((6 - self.df['inq_last_6mths'].clip(0, 6)) / 6) * 100 * 0.10
        
        self.df['credit_behavior_score'] = (
            credit_component + dti_component + delinq_component + inquiry_component
        )

def encode_categoricals(df):
    """Encode categorical features"""
    df_encoded = df.copy()
    
    # One-hot encode
    nominal_cols = ['home_ownership', 'loan_purpose', 'grade']
    for col in nominal_cols:
        if col in df_encoded.columns:
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
    
    return df_encoded

def analyze_features(df, target='loan_status'):
    """Show feature correlations"""
    numeric_features = [
        'payment_to_income_ratio', 'loan_to_income_ratio',
        'credit_score', 'employment_stability_score',
        'total_risk_flags', 'residual_income',
        'credit_behavior_score', 'dti', 'interest_rate', 'revol_util'
    ]
    
    correlations = df[numeric_features + [target]].corr()[target].drop(target).abs().sort_values(ascending=False)
    
    print("\nTop Features (by correlation with default):")
    for i, (feat, corr) in enumerate(correlations.head(10).items(), 1):
        print(f"{i:2d}. {feat:35s} {corr:.4f}")
    
    return correlations

def visualize_features(df, output='outputs/2_feature_analysis.png'):
    """Create feature visualizations"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Credit Risk Feature Analysis', fontsize=16, fontweight='bold')
    
    df.boxplot(column='payment_to_income_ratio', by='loan_status', ax=axes[0, 0])
    axes[0, 0].set_title('Payment-to-Income Ratio')
    axes[0, 0].set_xlabel('Loan Status (0=Paid, 1=Default)')
    
    df.boxplot(column='credit_behavior_score', by='loan_status', ax=axes[0, 1])
    axes[0, 1].set_title('Credit Behavior Score')
    
    flag_default = df.groupby('total_risk_flags')['loan_status'].mean() * 100
    flag_default.plot(kind='bar', ax=axes[0, 2], color='coral')
    axes[0, 2].set_title('Default Rate by Risk Flags')
    axes[0, 2].set_ylabel('Default Rate (%)')
    
    df.boxplot(column='credit_score', by='loan_status', ax=axes[1, 0])
    axes[1, 0].set_title('Credit Score')
    
    df.boxplot(column='residual_income', by='loan_status', ax=axes[1, 1])
    axes[1, 1].set_title('Residual Income')
    
    df.boxplot(column='loan_to_income_ratio', by='loan_status', ax=axes[1, 2])
    axes[1, 2].set_title('Loan-to-Income Ratio')
    
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"Saved: {output}")
    plt.close()

if __name__ == "__main__":
    df = pd.read_csv('data/1_loan_data_raw.csv')
    print(f"Loaded: {df.shape}")
    
    engineer = CreditFeatures(df)
    df_featured = engineer.create_all_features()
    
    df_final = encode_categoricals(df_featured)
    
    print(f"Features created: {len(df_final.columns) - len(df.columns)}")
    
    correlations = analyze_features(df_final)
    visualize_features(df_final)
    
    df_final.to_csv('data/2_loan_data_processed.csv', index=False)
    print(f"Saved: data/2_loan_data_processed.csv")
    print(f"Final shape: {df_final.shape}")