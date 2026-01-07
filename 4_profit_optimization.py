"""
Credit Risk ML Project - Profit Optimization
Finds optimal decision threshold to maximize profit
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import confusion_matrix

class LoanEconomics:
    """Calculate lending economics"""
    
    def __init__(self, avg_loan=15000, profit=2000):
        self.avg_loan = avg_loan
        self.profit = profit
        self.loss = -avg_loan
        
        print(f"Loan Economics:")
        print(f"  Avg loan:      ${self.avg_loan:,}")
        print(f"  Profit/good:   ${self.profit:,}")
        print(f"  Loss/default:  ${self.loss:,}")
        print(f"  Cost ratio:    {abs(self.loss/self.profit):.1f}:1")
    
    def calculate_profit(self, cm):
        """Calculate profit from confusion matrix"""
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        
        revenue = tn * self.profit
        losses = fn * self.loss
        total = revenue + losses
        
        return {
            'profit': total,
            'revenue': revenue,
            'losses': losses,
            'approval_rate': (tn + fn) / (tn + fp + fn + tp),
            'loans_approved': tn + fn
        }

class ThresholdOptimizer:
    """Optimize decision threshold for maximum profit"""
    
    def __init__(self, model, economics):
        self.model = model
        self.economics = economics
        self.results = []
    
    def optimize(self, X_test, y_test):
        """Find optimal threshold"""
        thresholds = np.linspace(0.1, 0.9, 81)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        print(f"\nTesting {len(thresholds)} thresholds...")
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            cm = confusion_matrix(y_test, y_pred)
            profit_info = self.economics.calculate_profit(cm)
            
            self.results.append({
                'threshold': threshold,
                'profit': profit_info['profit'],
                'revenue': profit_info['revenue'],
                'losses': profit_info['losses'],
                'approval_rate': profit_info['approval_rate'],
                'loans_approved': profit_info['loans_approved']
            })
        
        self.results_df = pd.DataFrame(self.results)
        
        optimal_idx = self.results_df['profit'].idxmax()
        self.optimal_threshold = self.results_df.loc[optimal_idx, 'threshold']
        self.optimal_profit = self.results_df.loc[optimal_idx, 'profit']
        
        default_result = self.results_df[self.results_df['threshold'].round(2) == 0.50].iloc[0]
        
        print(f"\nDefault threshold (0.50):")
        print(f"  Profit:        ${default_result['profit']:,.0f}")
        print(f"  Approval rate: {default_result['approval_rate']:.1%}")
        
        print(f"\nOptimal threshold ({self.optimal_threshold:.2f}):")
        print(f"  Profit:        ${self.optimal_profit:,.0f}")
        print(f"  Approval rate: {self.results_df.loc[optimal_idx, 'approval_rate']:.1%}")
        
        improvement = self.optimal_profit - default_result['profit']
        improvement_pct = (improvement / abs(default_result['profit'])) * 100
        
        print(f"\nImprovement:")
        print(f"  Additional:    ${improvement:,.0f}")
        print(f"  Percentage:    {improvement_pct:+.1f}%")
        
        return self.optimal_threshold, self.optimal_profit
    
    def show_strategies(self):
        """Show different business strategies"""
        conservative_idx = self.results_df['losses'].abs().idxmin()
        optimal_idx = self.results_df['profit'].idxmax()
        aggressive_idx = self.results_df['approval_rate'].idxmax()
        
        strategies = {
            'Conservative (Min Risk)': self.results_df.loc[conservative_idx],
            'Optimal (Max Profit)': self.results_df.loc[optimal_idx],
            'Aggressive (Max Volume)': self.results_df.loc[aggressive_idx]
        }
        
        print("\nBusiness Strategies:")
        for name, data in strategies.items():
            print(f"\n{name}:")
            print(f"  Threshold:     {data['threshold']:.2f}")
            print(f"  Profit:        ${data['profit']:,.0f}")
            print(f"  Approval rate: {data['approval_rate']:.1%}")
            print(f"  Loans:         {int(data['loans_approved'])}")

def create_optimization_plots(optimizer, output='outputs/4_threshold_optimization.png'):
    """Create optimization visualizations"""
    results = optimizer.results_df
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Threshold Optimization Analysis', fontsize=16, fontweight='bold')
    
    # Profit vs Threshold
    ax = axes[0, 0]
    ax.plot(results['threshold'], results['profit'], 'b-', linewidth=2)
    ax.axvline(optimizer.optimal_threshold, color='red', linestyle='--', 
               label=f'Optimal: {optimizer.optimal_threshold:.2f}')
    ax.axvline(0.5, color='gray', linestyle=':', label='Default: 0.50')
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('Total Profit ($)')
    ax.set_title('Profit vs Threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
    
    # Approval Rate
    ax = axes[0, 1]
    ax.plot(results['threshold'], results['approval_rate'] * 100, 'g-', linewidth=2)
    ax.axvline(optimizer.optimal_threshold, color='red', linestyle='--')
    ax.axvline(0.5, color='gray', linestyle=':')
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('Approval Rate (%)')
    ax.set_title('Approval Rate vs Threshold')
    ax.grid(True, alpha=0.3)
    
    # Revenue and Losses
    ax = axes[0, 2]
    ax.plot(results['threshold'], results['revenue'], 'g-', linewidth=2, label='Revenue')
    ax.plot(results['threshold'], results['losses'], 'r-', linewidth=2, label='Losses')
    ax.axvline(optimizer.optimal_threshold, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('Dollar Amount ($)')
    ax.set_title('Revenue vs Losses')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
    
    # Profit Distribution
    ax = axes[1, 0]
    ax.hist(results['profit'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    ax.axvline(optimizer.optimal_profit, color='red', linestyle='--', linewidth=2,
               label=f'Optimal: ${optimizer.optimal_profit/1e3:.0f}K')
    default_profit = results[results['threshold'].round(2) == 0.50].iloc[0]['profit']
    ax.axvline(default_profit, color='gray', linestyle=':', linewidth=2,
               label=f'Default: ${default_profit/1e3:.0f}K')
    ax.set_xlabel('Profit ($)')
    ax.set_ylabel('Frequency')
    ax.set_title('Profit Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Risk-Return Trade-off
    ax = axes[1, 1]
    scatter = ax.scatter(results['approval_rate'] * 100, results['profit'], 
                        c=results['threshold'], cmap='viridis', s=30, alpha=0.6)
    optimal_row = results[results['threshold'] == optimizer.optimal_threshold].iloc[0]
    ax.scatter(optimal_row['approval_rate'] * 100, optimal_row['profit'],
              color='red', s=200, marker='*', edgecolors='black', linewidths=2,
              label='Optimal', zorder=5)
    ax.set_xlabel('Approval Rate (%)')
    ax.set_ylabel('Profit ($)')
    ax.set_title('Risk-Return Trade-off')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Threshold')
    
    # Strategy Comparison
    ax = axes[1, 2]
    conservative_idx = results['losses'].abs().idxmin()
    optimal_idx = results['profit'].idxmax()
    aggressive_idx = results['approval_rate'].idxmax()
    
    strategies = ['Conservative', 'Optimal', 'Aggressive']
    profits = [
        results.loc[conservative_idx, 'profit'],
        results.loc[optimal_idx, 'profit'],
        results.loc[aggressive_idx, 'profit']
    ]
    colors = ['orange', 'green', 'blue']
    
    bars = ax.bar(strategies, profits, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Profit ($)')
    ax.set_title('Strategy Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'${height/1e3:.0f}K', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f"Saved: {output}")
    plt.close()

if __name__ == "__main__":
    # Load model
    with open('models/3_credit_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    scaler = model_data['scaler']
    
    # Load test data
    df = pd.read_csv('data/2_loan_data_processed.csv')
    
    from sklearn.model_selection import train_test_split
    
    selected_features = model_data['feature_names']
    X = df[selected_features].fillna(df[selected_features].median())
    y = df['loan_status']
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    X_test_scaled = scaler.transform(X_test)
    
    # Optimize
    economics = LoanEconomics()
    optimizer = ThresholdOptimizer(model, economics)
    
    optimal_threshold, optimal_profit = optimizer.optimize(X_test_scaled, y_test)
    optimizer.show_strategies()
    
    create_optimization_plots(optimizer)
    
    print(f"\nOptimal threshold: {optimal_threshold:.2f}")
    print(f"Maximum profit: ${optimal_profit:,.0f}")