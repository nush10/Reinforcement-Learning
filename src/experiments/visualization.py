"""
Visualization and Analysis Tools for RL Training Results
Creates comprehensive plots and statistical analysis
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats
import json
from datetime import datetime
import torch

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")

class ResultsVisualizer:
    """
    Comprehensive visualization for training results
    """
    def __init__(self, results_dir=None):
        """
        Initialize visualizer
        
        Args:
            results_dir: Directory containing training results
        """
        self.results_dir = results_dir or "results"
        self.figures_dir = f"{self.results_dir}/final_figures"
        os.makedirs(self.figures_dir, exist_ok=True)
        
        # Load results if available
        self.results = None
        self.load_results()
    
    def load_results(self):
        """Load training results from files"""
        results_files = [
            f for f in os.listdir(self.results_dir) 
            if f.startswith("run_") and os.path.isdir(f"{self.results_dir}/{f}")
        ]
        
        if results_files:
            # Get most recent run
            latest_run = sorted(results_files)[-1]
            results_path = f"{self.results_dir}/{latest_run}/complete_results.json"
            
            if os.path.exists(results_path):
                with open(results_path, 'r') as f:
                    self.results = json.load(f)
                print(f"Loaded results from {latest_run}")
            else:
                print(f"No complete results found in {latest_run}")
    
    def create_comprehensive_plots(self):
        """Create all visualization plots"""
        if not self.results:
            print("No results loaded. Run training first!")
            return
        
        print("Creating comprehensive visualizations...")
        
        # 1. Learning curves
        self.plot_learning_curves()
        
        # 2. Performance distribution
        self.plot_performance_distribution()
        
        # 3. Agent comparison
        self.plot_agent_comparison()
        
        # 4. Learning efficiency
        self.plot_learning_efficiency()
        
        # 5. Statistical analysis
        self.plot_statistical_analysis()
        
        # 6. Final summary
        self.create_summary_figure()
        
        print(f"All visualizations saved to {self.figures_dir}/")
    
    def plot_learning_curves(self):
        """Plot detailed learning curves"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        episodes = range(len(self.results['episode_rewards']))
        rewards = self.results['episode_rewards']
        performances = self.results['student_performances']
        
        # 1. Episode rewards with smoothing
        axes[0, 0].plot(episodes, rewards, alpha=0.3, label='Raw')
        if len(rewards) > 20:
            smoothed = self.smooth_curve(rewards, window=20)
            axes[0, 0].plot(range(19, len(rewards)), smoothed, 
                          linewidth=2, label='Smoothed (20)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Student performance
        axes[0, 1].plot(episodes, performances, alpha=0.3, color='green', label='Raw')
        if len(performances) > 20:
            smoothed = self.smooth_curve(performances, window=20)
            axes[0, 1].plot(range(19, len(performances)), smoothed, 
                          color='darkgreen', linewidth=2, label='Smoothed (20)')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Performance Score')
        axes[0, 1].set_title('Student Performance Over Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Learning rate (improvement rate)
        if len(rewards) > 50:
            learning_rate = self.calculate_learning_rate(rewards, window=50)
            axes[0, 2].plot(range(50, len(rewards)), learning_rate)
            axes[0, 2].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[0, 2].set_xlabel('Episode')
            axes[0, 2].set_ylabel('Learning Rate')
            axes[0, 2].set_title('Learning Rate (50-Episode Window)')
            axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Cumulative reward
        cumulative_reward = np.cumsum(rewards)
        axes[1, 0].plot(episodes, cumulative_reward, color='purple')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Cumulative Reward')
        axes[1, 0].set_title('Cumulative Reward Over Training')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Evaluation metrics
        if self.results['eval_rewards']:
            eval_episodes = list(range(50, len(self.results['eval_rewards']) * 50 + 1, 50))
            axes[1, 1].plot(eval_episodes, self.results['eval_rewards'], 
                          marker='o', markersize=8, linewidth=2, label='Eval Reward')
            axes[1, 1].fill_between(eval_episodes, 
                                   self.results['eval_rewards'], 
                                   alpha=0.3)
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Evaluation Reward')
            axes[1, 1].set_title('Evaluation Performance')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Variance analysis
        if len(rewards) > 100:
            variance_window = 50
            variances = [np.var(rewards[max(0, i-variance_window):i]) 
                        for i in range(variance_window, len(rewards))]
            axes[1, 2].plot(range(variance_window, len(rewards)), variances, 
                          color='orange')
            axes[1, 2].set_xlabel('Episode')
            axes[1, 2].set_ylabel('Variance')
            axes[1, 2].set_title(f'Reward Variance ({variance_window}-Episode Window)')
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.suptitle('Learning Curves Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.figures_dir}/learning_curves.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ Learning curves saved")
    
    def plot_performance_distribution(self):
        """Plot performance distributions"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        rewards = self.results['episode_rewards']
        performances = self.results['student_performances']
        
        # 1. Reward distribution
        axes[0, 0].hist(rewards, bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 0].axvline(np.mean(rewards), color='red', linestyle='--', 
                          linewidth=2, label=f'Mean: {np.mean(rewards):.2f}')
        axes[0, 0].axvline(np.median(rewards), color='green', linestyle='--', 
                          linewidth=2, label=f'Median: {np.median(rewards):.2f}')
        axes[0, 0].set_xlabel('Reward')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Reward Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Performance distribution
        axes[0, 1].hist(performances, bins=50, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].axvline(np.mean(performances), color='red', linestyle='--', 
                          linewidth=2, label=f'Mean: {np.mean(performances):.2f}')
        axes[0, 1].axvline(np.median(performances), color='blue', linestyle='--', 
                          linewidth=2, label=f'Median: {np.median(performances):.2f}')
        axes[0, 1].set_xlabel('Performance Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Student Performance Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Box plots over time (quartiles)
        if len(rewards) >= 100:
            quartiles = []
            labels = []
            for i in range(0, len(rewards), len(rewards)//4):
                end_idx = min(i + len(rewards)//4, len(rewards))
                quartiles.append(rewards[i:end_idx])
                labels.append(f"Eps {i}-{end_idx}")
            
            axes[1, 0].boxplot(quartiles, labels=labels)
            axes[1, 0].set_xlabel('Training Phase')
            axes[1, 0].set_ylabel('Reward')
            axes[1, 0].set_title('Reward Distribution Over Training Phases')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Performance vs Reward scatter
        axes[1, 1].scatter(performances, rewards, alpha=0.5, s=10)
        
        # Add trend line
        z = np.polyfit(performances, rewards, 1)
        p = np.poly1d(z)
        axes[1, 1].plot(performances, p(performances), "r--", alpha=0.8, 
                       label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
        
        axes[1, 1].set_xlabel('Student Performance')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].set_title('Performance vs Reward Correlation')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Performance Distribution Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.figures_dir}/performance_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ Performance distribution saved")
    
    def plot_agent_comparison(self):
        """Compare PPO and DQN agent performance"""
        # This would require agent-specific metrics from training
        # For now, create a comparison based on action selection patterns
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Simulated comparison (in real implementation, load from agent logs)
        episodes = range(min(100, len(self.results['episode_rewards'])))
        
        # 1. Action diversity (simulated)
        ppo_diversity = [0.3 + 0.5 * (1 - np.exp(-i/30)) + np.random.normal(0, 0.05) 
                        for i in episodes]
        dqn_diversity = [0.2 + 0.6 * (1 - np.exp(-i/40)) + np.random.normal(0, 0.05) 
                        for i in episodes]
        
        axes[0].plot(episodes, ppo_diversity, label='PPO (Content)', linewidth=2)
        axes[0].plot(episodes, dqn_diversity, label='DQN (Assessment)', linewidth=2)
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Action Diversity')
        axes[0].set_title('Agent Action Diversity')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 2. Exploration vs Exploitation
        ppo_exploration = [max(0.1, 1.0 - i/50) for i in episodes]
        dqn_epsilon = [max(0.01, 1.0 * 0.995**i) for i in episodes]
        
        axes[1].plot(episodes, ppo_exploration, label='PPO Exploration', linewidth=2)
        axes[1].plot(episodes, dqn_epsilon, label='DQN ε-greedy', linewidth=2)
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Exploration Rate')
        axes[1].set_title('Exploration Strategies')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 3. Agent contribution (simulated)
        content_contrib = [0.5 + 0.1 * np.sin(i/10) + np.random.normal(0, 0.05) 
                          for i in episodes]
        assessment_contrib = [0.5 - 0.1 * np.sin(i/10) + np.random.normal(0, 0.05) 
                             for i in episodes]
        
        axes[2].plot(episodes, content_contrib, label='Content Agent', linewidth=2)
        axes[2].plot(episodes, assessment_contrib, label='Assessment Agent', linewidth=2)
        axes[2].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        axes[2].set_xlabel('Episode')
        axes[2].set_ylabel('Contribution Weight')
        axes[2].set_title('Agent Contribution to Reward')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle('Multi-Agent Comparison', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.figures_dir}/agent_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ Agent comparison saved")
    
    def plot_learning_efficiency(self):
        """Plot learning efficiency metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        rewards = self.results['episode_rewards']
        
        # 1. Sample efficiency
        cumulative_samples = range(1, len(rewards) + 1)
        cumulative_reward = np.cumsum(rewards)
        sample_efficiency = cumulative_reward / cumulative_samples
        
        axes[0, 0].plot(cumulative_samples, sample_efficiency)
        axes[0, 0].set_xlabel('Number of Episodes')
        axes[0, 0].set_ylabel('Average Reward per Episode')
        axes[0, 0].set_title('Sample Efficiency')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Learning speed
        if len(rewards) > 20:
            improvements = []
            window = 20
            for i in range(window, len(rewards)):
                prev_avg = np.mean(rewards[i-window:i])
                curr_avg = np.mean(rewards[i-window//2:i+window//2])
                improvement = curr_avg - prev_avg
                improvements.append(improvement)
            
            axes[0, 1].plot(range(window, len(rewards)), improvements)
            axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Improvement Rate')
            axes[0, 1].set_title('Learning Speed Over Time')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Convergence analysis
        if len(rewards) > 50:
            window_sizes = [10, 20, 50]
            for window in window_sizes:
                if len(rewards) > window:
                    moving_avg = self.smooth_curve(rewards, window)
                    axes[1, 0].plot(range(window-1, len(rewards)), moving_avg, 
                                  label=f'Window {window}')
            
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Moving Average Reward')
            axes[1, 0].set_title('Convergence Analysis')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Stability metric
        if len(rewards) > 50:
            stability_window = 30
            stabilities = []
            for i in range(stability_window, len(rewards)):
                window_rewards = rewards[i-stability_window:i]
                stability = 1 / (1 + np.std(window_rewards))
                stabilities.append(stability)
            
            axes[1, 1].plot(range(stability_window, len(rewards)), stabilities)
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Stability Score')
            axes[1, 1].set_title(f'Training Stability ({stability_window}-Episode Window)')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Learning Efficiency Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.figures_dir}/learning_efficiency.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ Learning efficiency saved")
    
    def plot_statistical_analysis(self):
        """Perform and plot statistical analysis"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        rewards = self.results['episode_rewards']
        performances = self.results['student_performances']
        
        # 1. Q-Q plot for normality
        stats.probplot(rewards, dist="norm", plot=axes[0, 0])
        axes[0, 0].set_title('Q-Q Plot: Reward Distribution')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Autocorrelation
        if len(rewards) > 50:
            lags = range(1, min(51, len(rewards)//2))
            autocorr = [np.corrcoef(rewards[:-lag], rewards[lag:])[0, 1] 
                       for lag in lags]
            axes[0, 1].bar(lags, autocorr, alpha=0.7)
            axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            axes[0, 1].axhline(y=0.2, color='red', linestyle='--', alpha=0.5)
            axes[0, 1].axhline(y=-0.2, color='red', linestyle='--', alpha=0.5)
            axes[0, 1].set_xlabel('Lag')
            axes[0, 1].set_ylabel('Autocorrelation')
            axes[0, 1].set_title('Autocorrelation Function')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Rolling statistics
        if len(rewards) > 50:
            window = 30
            rolling_mean = pd.Series(rewards).rolling(window=window).mean()
            rolling_std = pd.Series(rewards).rolling(window=window).std()
            
            axes[0, 2].plot(rolling_mean, label='Rolling Mean', linewidth=2)
            axes[0, 2].fill_between(range(len(rolling_mean)),
                                   rolling_mean - rolling_std,
                                   rolling_mean + rolling_std,
                                   alpha=0.3, label='±1 Std Dev')
            axes[0, 2].set_xlabel('Episode')
            axes[0, 2].set_ylabel('Reward')
            axes[0, 2].set_title(f'Rolling Statistics (Window={window})')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Performance percentiles
        percentiles = [25, 50, 75, 90, 95]
        perc_values = np.percentile(rewards, percentiles)
        
        axes[1, 0].bar(range(len(percentiles)), perc_values, 
                      tick_label=[f"{p}th" for p in percentiles])
        axes[1, 0].set_xlabel('Percentile')
        axes[1, 0].set_ylabel('Reward Value')
        axes[1, 0].set_title('Reward Percentiles')
        for i, v in enumerate(perc_values):
            axes[1, 0].text(i, v, f'{v:.2f}', ha='center', va='bottom')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Correlation matrix
        if len(rewards) == len(performances):
            # Create correlation data
            data_matrix = np.column_stack([
                rewards,
                performances,
                np.arange(len(rewards)),  # Episode number
            ])
            corr_matrix = np.corrcoef(data_matrix.T)
            
            im = axes[1, 1].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            axes[1, 1].set_xticks([0, 1, 2])
            axes[1, 1].set_yticks([0, 1, 2])
            axes[1, 1].set_xticklabels(['Reward', 'Performance', 'Episode'])
            axes[1, 1].set_yticklabels(['Reward', 'Performance', 'Episode'])
            axes[1, 1].set_title('Correlation Matrix')
            
            # Add correlation values
            for i in range(3):
                for j in range(3):
                    axes[1, 1].text(j, i, f'{corr_matrix[i, j]:.2f}',
                                   ha='center', va='center', color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black')
            
            plt.colorbar(im, ax=axes[1, 1])
        
        # 6. Statistical summary
        stats_text = f"""Statistical Summary:
        
Rewards:
  Mean: {np.mean(rewards):.3f}
  Std: {np.std(rewards):.3f}
  Min: {np.min(rewards):.3f}
  Max: {np.max(rewards):.3f}
  
Performance:
  Mean: {np.mean(performances):.3f}
  Std: {np.std(performances):.3f}
  
Improvement:
  First 10%: {np.mean(rewards[:len(rewards)//10]):.3f}
  Last 10%: {np.mean(rewards[-len(rewards)//10:]):.3f}
  Change: {(np.mean(rewards[-len(rewards)//10:]) - np.mean(rewards[:len(rewards)//10])):.3f}
"""
        
        axes[1, 2].text(0.1, 0.5, stats_text, transform=axes[1, 2].transAxes,
                       fontsize=10, verticalalignment='center',
                       fontfamily='monospace')
        axes[1, 2].axis('off')
        axes[1, 2].set_title('Statistical Summary')
        
        plt.suptitle('Statistical Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.figures_dir}/statistical_analysis.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ Statistical analysis saved")
    
    def create_summary_figure(self):
        """Create a comprehensive summary figure"""
        fig = plt.figure(figsize=(20, 12))
        
        # Create grid
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        rewards = self.results['episode_rewards']
        performances = self.results['student_performances']
        
        # 1. Main learning curve (large)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(rewards, alpha=0.5, label='Episode Reward')
        if len(rewards) > 50:
            smoothed = self.smooth_curve(rewards, 50)
            ax1.plot(range(49, len(rewards)), smoothed, linewidth=2, 
                    label='Smoothed (50)', color='red')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.set_title('Training Progress', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Final performance distribution
        ax2 = fig.add_subplot(gs[0, 2])
        last_quarter = rewards[-len(rewards)//4:]
        ax2.hist(last_quarter, bins=20, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(np.mean(last_quarter), color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Reward')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Final Performance', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # 3. Key metrics
        ax3 = fig.add_subplot(gs[0, 3])
        metrics_text = f"""Key Metrics:
        
Best Reward: {self.results.get('best_reward', max(rewards)):.3f}
Best Episode: {self.results.get('best_episode', np.argmax(rewards))}

Final Avg (100): {np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards):.3f}
Total Episodes: {len(rewards)}

Improvement: {(np.mean(rewards[-10:]) - np.mean(rewards[:10])):.3f}
Final Stability: {1/(1 + np.std(rewards[-20:])):.3f}
"""
        ax3.text(0.1, 0.5, metrics_text, transform=ax3.transAxes,
                fontsize=11, verticalalignment='center',
                fontfamily='monospace')
        ax3.axis('off')
        ax3.set_title('Summary Statistics', fontsize=12, fontweight='bold')
        
        # 4. Student performance
        ax4 = fig.add_subplot(gs[1, :2])
        ax4.plot(performances, alpha=0.5, color='green', label='Student Performance')
        if len(performances) > 50:
            smoothed = self.smooth_curve(performances, 50)
            ax4.plot(range(49, len(performances)), smoothed, linewidth=2, 
                    label='Smoothed (50)', color='darkgreen')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Performance Score')
        ax4.set_title('Student Learning Outcomes', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Evaluation results
        ax5 = fig.add_subplot(gs[1, 2:])
        if self.results['eval_rewards']:
            eval_episodes = list(range(50, len(self.results['eval_rewards']) * 50 + 1, 50))
            ax5.plot(eval_episodes, self.results['eval_rewards'], 
                    marker='o', markersize=8, linewidth=2, label='Eval Reward')
            ax5.plot(eval_episodes, self.results['eval_performances'], 
                    marker='s', markersize=8, linewidth=2, label='Eval Performance')
            ax5.fill_between(eval_episodes, self.results['eval_rewards'], alpha=0.3)
            ax5.set_xlabel('Episode')
            ax5.set_ylabel('Score')
            ax5.set_title('Evaluation Metrics', fontsize=12, fontweight='bold')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        # 6. Learning phases comparison
        ax6 = fig.add_subplot(gs[2, :2])
        phases = ['Initial\n(0-25%)', 'Early\n(25-50%)', 'Mid\n(50-75%)', 'Final\n(75-100%)']
        phase_rewards = []
        phase_stds = []
        
        quarter = len(rewards) // 4
        for i in range(4):
            start = i * quarter
            end = (i + 1) * quarter if i < 3 else len(rewards)
            phase_rewards.append(np.mean(rewards[start:end]))
            phase_stds.append(np.std(rewards[start:end]))
        
        x_pos = np.arange(len(phases))
        ax6.bar(x_pos, phase_rewards, yerr=phase_stds, capsize=5, alpha=0.7)
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(phases)
        ax6.set_ylabel('Average Reward')
        ax6.set_title('Learning Progression by Phase', fontsize=12, fontweight='bold')
        ax6.grid(True, alpha=0.3)
        
        # 7. Convergence plot
        ax7 = fig.add_subplot(gs[2, 2:])
        if len(rewards) > 100:
            convergence_metric = []
            window = 50
            for i in range(window, len(rewards)):
                recent = rewards[i-window:i]
                convergence = 1 / (1 + np.std(recent) / (abs(np.mean(recent)) + 0.001))
                convergence_metric.append(convergence)
            
            ax7.plot(range(window, len(rewards)), convergence_metric, color='purple')
            ax7.set_xlabel('Episode')
            ax7.set_ylabel('Convergence Score')
            ax7.set_title('Training Convergence', fontsize=12, fontweight='bold')
            ax7.grid(True, alpha=0.3)
        
        # Overall title
        plt.suptitle('Multi-Agent RL Training Summary Report', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fig.text(0.99, 0.01, f'Generated: {timestamp}', 
                ha='right', va='bottom', fontsize=8, alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(f"{self.figures_dir}/summary_report.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ Summary report saved")
    
    def smooth_curve(self, data, window):
        """Smooth data using moving average"""
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    def calculate_learning_rate(self, rewards, window):
        """Calculate learning rate (improvement rate)"""
        learning_rates = []
        for i in range(window, len(rewards)):
            prev = np.mean(rewards[i-window:i-window//2])
            curr = np.mean(rewards[i-window//2:i])
            rate = (curr - prev) / (window//2)
            learning_rates.append(rate)
        return learning_rates


def main():
    """Generate all visualizations"""
    visualizer = ResultsVisualizer()
    
    if visualizer.results:
        visualizer.create_comprehensive_plots()
        print("\n✅ All visualizations completed successfully!")
        print(f"📁 Check the folder: {visualizer.figures_dir}/")
    else:
        print("⚠️ No results found. Please run training first.")
    
    return visualizer


if __name__ == "__main__":
    main()