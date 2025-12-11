"""
Evaluation Framework for Comparative Analysis
Compares multi-agent RL system with baseline methods
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json
import time
from tqdm import tqdm
import pandas as pd
from datetime import datetime

from environment.tutorial_environment import TutorialEnvironment
from agents.multi_agent_system import MultiAgentOrchestrator
from rl_components.ppo_agent import PPOAgent
from rl_components.dqn_agent import DQNAgent

# Set style
sns.set_style("whitegrid")
sns.set_palette("Set2")

class BaselineAgent:
    """Base class for baseline agents"""
    def __init__(self, name):
        self.name = name
        
    def select_action(self, state):
        raise NotImplementedError
        
    def update(self, experience):
        pass  # Most baselines don't learn

class RandomBaseline(BaselineAgent):
    """Random action selection baseline"""
    def __init__(self, action_dim=20):
        super().__init__("Random")
        self.action_dim = action_dim
        
    def select_action(self, state):
        return {
            'content_id': np.random.randint(0, self.action_dim),
            'assessment_type': np.random.randint(0, 10),
            'difficulty_adjustment': np.random.uniform(-0.5, 0.5)
        }

class FixedCurriculumBaseline(BaselineAgent):
    """Fixed curriculum progression baseline"""
    def __init__(self):
        super().__init__("Fixed Curriculum")
        self.current_content = 0
        self.step_count = 0
        
    def select_action(self, state):
        # Progress through content sequentially
        action = {
            'content_id': self.current_content,
            'assessment_type': min(self.step_count // 5, 9),  # Increase assessment difficulty
            'difficulty_adjustment': min(self.step_count * 0.01, 0.5)  # Gradual difficulty increase
        }
        
        self.step_count += 1
        if self.step_count % 3 == 0:  # Move to next content every 3 steps
            self.current_content = (self.current_content + 1) % 20
            
        return action

class SingleAgentRLBaseline(BaselineAgent):
    """Single PPO agent baseline (no multi-agent coordination)"""
    def __init__(self, state_dim=20, action_dim=20):
        super().__init__("Single Agent RL")
        self.ppo_agent = PPOAgent(state_dim, action_dim)
        self.training = True
        
    def select_action(self, state):
        action_id, _ = self.ppo_agent.select_action(state)
        return {
            'content_id': action_id,
            'assessment_type': action_id % 10,  # Simple mapping
            'difficulty_adjustment': 0.0
        }
    
    def update(self, experiences):
        """Update the single agent"""
        for exp in experiences:
            self.ppo_agent.store_transition(
                exp['state'],
                exp['action'],
                exp.get('log_prob', 0),
                exp['reward'],
                exp['done']
            )
        
        if len(self.ppo_agent.memory) >= 32:
            self.ppo_agent.update()

class AdaptiveDifficultyBaseline(BaselineAgent):
    """Adaptive difficulty based on performance (rule-based)"""
    def __init__(self):
        super().__init__("Adaptive Difficulty")
        self.performance_history = []
        self.current_difficulty = 0.5
        
    def select_action(self, state):
        # Adjust difficulty based on recent performance
        if len(self.performance_history) >= 3:
            recent_avg = np.mean(self.performance_history[-3:])
            if recent_avg > 0.7:
                self.current_difficulty = min(1.0, self.current_difficulty + 0.1)
            elif recent_avg < 0.3:
                self.current_difficulty = max(0.0, self.current_difficulty - 0.1)
        
        # Select content based on difficulty
        content_id = int(self.current_difficulty * 19)
        
        return {
            'content_id': content_id,
            'assessment_type': min(int(self.current_difficulty * 10), 9),
            'difficulty_adjustment': self.current_difficulty - 0.5
        }
    
    def update_performance(self, performance):
        """Update performance history"""
        self.performance_history.append(performance)

class EvaluationFramework:
    """
    Comprehensive evaluation framework for comparing methods
    """
    def __init__(self, num_eval_episodes=50):
        self.num_eval_episodes = num_eval_episodes
        self.env = TutorialEnvironment(num_students=50)
        
        # Results storage
        self.results = {}
        self.detailed_results = {}
        
        # Statistical tests
        self.statistical_results = {}
        
        # Create evaluation directory
        self.eval_dir = f"results/evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.eval_dir, exist_ok=True)
        os.makedirs(f"{self.eval_dir}/plots", exist_ok=True)
    
    def load_trained_model(self):
        """Load the best trained multi-agent model"""
        orchestrator = MultiAgentOrchestrator()
        
        # Check if best model exists
        if os.path.exists("checkpoints/best_model_content.pt"):
            try:
                orchestrator.load("checkpoints/best_model")
                print("✓ Loaded best trained model")
            except:
                print("⚠ Could not load best model, using untrained model")
        else:
            print("⚠ No trained model found, using untrained model")
            
        return orchestrator
    
    def evaluate_method(self, method, method_name):
        """
        Evaluate a single method
        
        Args:
            method: Agent/method to evaluate
            method_name: Name for logging
            
        Returns:
            Dictionary of evaluation metrics
        """
        print(f"\nEvaluating {method_name}...")
        
        rewards = []
        performances = []
        episode_lengths = []
        knowledge_improvements = []
        engagement_scores = []
        completion_rates = []
        
        # Progress bar for evaluation
        for episode in tqdm(range(self.num_eval_episodes), desc=f"{method_name}"):
            state = self.env.reset()
            initial_knowledge = self.env.current_student.knowledge_level
            
            episode_reward = 0
            episode_length = 0
            episode_performances = []
            completed_contents = 0
            total_contents = 0
            
            done = False
            max_steps = 50
            
            while not done and episode_length < max_steps:
                # Get action from method
                if hasattr(method, 'coordinate_action'):
                    # Multi-agent system
                    action = method.coordinate_action(state)
                else:
                    # Baseline methods
                    action = method.select_action(state)
                
                # Execute in environment
                next_state, reward, done, info = self.env.step(action)
                
                # Track metrics
                episode_reward += reward
                episode_performances.append(info['performance']['score'])
                
                if info['performance']['completed']:
                    completed_contents += 1
                total_contents += 1
                
                # Update method if it learns
                if hasattr(method, 'update_performance'):
                    method.update_performance(info['performance']['score'])
                
                state = next_state
                episode_length += 1
            
            # Calculate metrics
            final_knowledge = self.env.current_student.knowledge_level
            knowledge_improvement = final_knowledge - initial_knowledge
            
            rewards.append(episode_reward)
            performances.append(np.mean(episode_performances))
            episode_lengths.append(episode_length)
            knowledge_improvements.append(knowledge_improvement)
            engagement_scores.append(np.mean(episode_performances) * (episode_length / max_steps))
            completion_rates.append(completed_contents / total_contents if total_contents > 0 else 0)
        
        # Compile results
        results = {
            'method': method_name,
            'rewards': {
                'mean': np.mean(rewards),
                'std': np.std(rewards),
                'median': np.median(rewards),
                'min': np.min(rewards),
                'max': np.max(rewards),
                'raw': rewards
            },
            'performance': {
                'mean': np.mean(performances),
                'std': np.std(performances),
                'median': np.median(performances),
                'raw': performances
            },
            'episode_length': {
                'mean': np.mean(episode_lengths),
                'std': np.std(episode_lengths),
                'raw': episode_lengths
            },
            'knowledge_improvement': {
                'mean': np.mean(knowledge_improvements),
                'std': np.std(knowledge_improvements),
                'raw': knowledge_improvements
            },
            'engagement': {
                'mean': np.mean(engagement_scores),
                'std': np.std(engagement_scores),
                'raw': engagement_scores
            },
            'completion_rate': {
                'mean': np.mean(completion_rates),
                'std': np.std(completion_rates),
                'raw': completion_rates
            }
        }
        
        return results
    
    def run_comparative_evaluation(self):
        """Run evaluation comparing all methods"""
        print("="*60)
        print("Starting Comparative Evaluation")
        print("="*60)
        
        # Initialize methods
        methods = {
            'Multi-Agent RL (Ours)': self.load_trained_model(),
            'Random Baseline': RandomBaseline(),
            'Fixed Curriculum': FixedCurriculumBaseline(),
            'Single Agent RL': SingleAgentRLBaseline(),
            'Adaptive Difficulty': AdaptiveDifficultyBaseline()
        }
        
        # Set evaluation mode for multi-agent system
        if hasattr(methods['Multi-Agent RL (Ours)'], 'set_training'):
            methods['Multi-Agent RL (Ours)'].set_training(False)
        
        # Evaluate each method
        for method_name, method in methods.items():
            self.results[method_name] = self.evaluate_method(method, method_name)
        
        # Perform statistical analysis
        self.perform_statistical_analysis()
        
        # Generate plots
        self.generate_comparison_plots()
        
        # Save results
        self.save_results()
        
        # Print summary
        self.print_summary()
        
        return self.results
    
    def perform_statistical_analysis(self):
        """Perform statistical significance tests"""
        print("\nPerforming Statistical Analysis...")
        
        our_method = 'Multi-Agent RL (Ours)'
        our_rewards = self.results[our_method]['rewards']['raw']
        
        for baseline_name, baseline_results in self.results.items():
            if baseline_name == our_method:
                continue
            
            baseline_rewards = baseline_results['rewards']['raw']
            
            # Wilcoxon signed-rank test
            try:
                statistic, p_value = stats.wilcoxon(our_rewards, baseline_rewards)
                test_name = 'Wilcoxon'
            except:
                # Fall back to Mann-Whitney U if Wilcoxon fails
                statistic, p_value = stats.mannwhitneyu(our_rewards, baseline_rewards)
                test_name = 'Mann-Whitney U'
            
            # Effect size (Cohen's d)
            cohen_d = self.calculate_cohens_d(our_rewards, baseline_rewards)
            
            # Confidence interval
            ci_lower, ci_upper = self.calculate_confidence_interval(
                np.array(our_rewards) - np.array(baseline_rewards)
            )
            
            self.statistical_results[baseline_name] = {
                'test': test_name,
                'statistic': statistic,
                'p_value': p_value,
                'significant': p_value < 0.05,
                'cohen_d': cohen_d,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'better': np.mean(our_rewards) > np.mean(baseline_rewards)
            }
    
    def calculate_cohens_d(self, group1, group2):
        """Calculate Cohen's d effect size"""
        mean1, mean2 = np.mean(group1), np.mean(group2)
        std1, std2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
        pooled_std = np.sqrt((std1**2 + std2**2) / 2)
        return (mean1 - mean2) / pooled_std if pooled_std > 0 else 0
    
    def calculate_confidence_interval(self, differences, confidence=0.95):
        """Calculate confidence interval"""
        mean = np.mean(differences)
        sem = stats.sem(differences)
        interval = sem * stats.t.ppf((1 + confidence) / 2, len(differences) - 1)
        return mean - interval, mean + interval
    
    def generate_comparison_plots(self):
        """Generate comprehensive comparison plots"""
        print("\nGenerating Comparison Plots...")
        
        # 1. Main comparison plot
        self.plot_main_comparison()
        
        # 2. Detailed metrics comparison
        self.plot_detailed_metrics()
        
        # 3. Learning efficiency comparison
        self.plot_learning_efficiency_comparison()
        
        # 4. Statistical significance plot
        self.plot_statistical_significance()
        
        # 5. Radar chart comparison
        self.plot_radar_comparison()
        
        print("✓ All comparison plots generated")
    
    def plot_main_comparison(self):
        """Main comparison bar plot"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        methods = list(self.results.keys())
        
        # Define colors - highlight our method
        colors = ['green' if m == 'Multi-Agent RL (Ours)' else 'lightblue' for m in methods]
        
        # 1. Reward comparison
        means = [self.results[m]['rewards']['mean'] for m in methods]
        stds = [self.results[m]['rewards']['std'] for m in methods]
        
        axes[0, 0].bar(range(len(methods)), means, yerr=stds, capsize=5, color=colors)
        axes[0, 0].set_xticks(range(len(methods)))
        axes[0, 0].set_xticklabels(methods, rotation=45, ha='right')
        axes[0, 0].set_ylabel('Average Reward')
        axes[0, 0].set_title('Reward Comparison')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Performance comparison
        means = [self.results[m]['performance']['mean'] for m in methods]
        stds = [self.results[m]['performance']['std'] for m in methods]
        
        axes[0, 1].bar(range(len(methods)), means, yerr=stds, capsize=5, color=colors)
        axes[0, 1].set_xticks(range(len(methods)))
        axes[0, 1].set_xticklabels(methods, rotation=45, ha='right')
        axes[0, 1].set_ylabel('Student Performance')
        axes[0, 1].set_title('Learning Performance')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Knowledge improvement
        means = [self.results[m]['knowledge_improvement']['mean'] for m in methods]
        stds = [self.results[m]['knowledge_improvement']['std'] for m in methods]
        
        axes[0, 2].bar(range(len(methods)), means, yerr=stds, capsize=5, color=colors)
        axes[0, 2].set_xticks(range(len(methods)))
        axes[0, 2].set_xticklabels(methods, rotation=45, ha='right')
        axes[0, 2].set_ylabel('Knowledge Gain')
        axes[0, 2].set_title('Knowledge Improvement')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Engagement scores
        means = [self.results[m]['engagement']['mean'] for m in methods]
        stds = [self.results[m]['engagement']['std'] for m in methods]
        
        axes[1, 0].bar(range(len(methods)), means, yerr=stds, capsize=5, color=colors)
        axes[1, 0].set_xticks(range(len(methods)))
        axes[1, 0].set_xticklabels(methods, rotation=45, ha='right')
        axes[1, 0].set_ylabel('Engagement Score')
        axes[1, 0].set_title('Student Engagement')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Completion rates
        means = [self.results[m]['completion_rate']['mean'] for m in methods]
        stds = [self.results[m]['completion_rate']['std'] for m in methods]
        
        axes[1, 1].bar(range(len(methods)), means, yerr=stds, capsize=5, color=colors)
        axes[1, 1].set_xticks(range(len(methods)))
        axes[1, 1].set_xticklabels(methods, rotation=45, ha='right')
        axes[1, 1].set_ylabel('Completion Rate')
        axes[1, 1].set_title('Content Completion')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Episode length (efficiency)
        means = [self.results[m]['episode_length']['mean'] for m in methods]
        stds = [self.results[m]['episode_length']['std'] for m in methods]
        
        axes[1, 2].bar(range(len(methods)), means, yerr=stds, capsize=5, color=colors)
        axes[1, 2].set_xticks(range(len(methods)))
        axes[1, 2].set_xticklabels(methods, rotation=45, ha='right')
        axes[1, 2].set_ylabel('Episode Length')
        axes[1, 2].set_title('Session Duration')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.suptitle('Comprehensive Method Comparison', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.eval_dir}/plots/main_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_detailed_metrics(self):
        """Detailed metrics with box plots"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        methods = list(self.results.keys())
        
        # 1. Reward distributions
        reward_data = [self.results[m]['rewards']['raw'] for m in methods]
        bp1 = axes[0, 0].boxplot(reward_data, tick_labels=methods, patch_artist=True)
        axes[0, 0].set_xticklabels(methods, rotation=45, ha='right')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Reward Distribution')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Color our method
        for i, box in enumerate(bp1['boxes']):
            if methods[i] == 'Multi-Agent RL (Ours)':
                box.set_facecolor('green')
                box.set_alpha(0.7)
            else:
                box.set_facecolor('lightblue')
        
        # 2. Performance distributions
        perf_data = [self.results[m]['performance']['raw'] for m in methods]
        bp2 = axes[0, 1].boxplot(perf_data, tick_labels=methods, patch_artist=True)
        axes[0, 1].set_xticklabels(methods, rotation=45, ha='right')
        axes[0, 1].set_ylabel('Performance')
        axes[0, 1].set_title('Performance Distribution')
        axes[0, 1].grid(True, alpha=0.3)
        
        for i, box in enumerate(bp2['boxes']):
            if methods[i] == 'Multi-Agent RL (Ours)':
                box.set_facecolor('green')
                box.set_alpha(0.7)
            else:
                box.set_facecolor('lightblue')
        
        # 3. Violin plot for rewards
        positions = range(len(methods))
        vp1 = axes[1, 0].violinplot(reward_data, positions=positions, showmeans=True, showmedians=True)
        axes[1, 0].set_xticks(positions)
        axes[1, 0].set_xticklabels(methods, rotation=45, ha='right')
        axes[1, 0].set_ylabel('Reward')
        axes[1, 0].set_title('Reward Distribution (Violin Plot)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Performance vs Reward scatter
        for i, method in enumerate(methods):
            perfs = self.results[method]['performance']['raw']
            rewards = self.results[method]['rewards']['raw']
            
            if method == 'Multi-Agent RL (Ours)':
                axes[1, 1].scatter(perfs, rewards, label=method, alpha=0.7, s=50, color='green')
            else:
                axes[1, 1].scatter(perfs, rewards, label=method, alpha=0.5, s=30)
        
        axes[1, 1].set_xlabel('Performance')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].set_title('Performance-Reward Relationship')
        axes[1, 1].legend(fontsize='small')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Detailed Metrics Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.eval_dir}/plots/detailed_metrics.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_learning_efficiency_comparison(self):
        """Compare learning efficiency across methods"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        methods = list(self.results.keys())
        
        # 1. Reward per step (efficiency)
        efficiency = []
        for method in methods:
            rewards = self.results[method]['rewards']['mean']
            steps = self.results[method]['episode_length']['mean']
            eff = rewards / steps if steps > 0 else 0
            efficiency.append(eff)
        
        colors = ['green' if m == 'Multi-Agent RL (Ours)' else 'lightblue' for m in methods]
        axes[0].bar(range(len(methods)), efficiency, color=colors)
        axes[0].set_xticks(range(len(methods)))
        axes[0].set_xticklabels(methods, rotation=45, ha='right')
        axes[0].set_ylabel('Reward per Step')
        axes[0].set_title('Learning Efficiency')
        axes[0].grid(True, alpha=0.3)
        
        # 2. Knowledge gain per step
        knowledge_efficiency = []
        for method in methods:
            knowledge = self.results[method]['knowledge_improvement']['mean']
            steps = self.results[method]['episode_length']['mean']
            eff = knowledge / steps if steps > 0 else 0
            knowledge_efficiency.append(eff)
        
        axes[1].bar(range(len(methods)), knowledge_efficiency, color=colors)
        axes[1].set_xticks(range(len(methods)))
        axes[1].set_xticklabels(methods, rotation=45, ha='right')
        axes[1].set_ylabel('Knowledge Gain per Step')
        axes[1].set_title('Knowledge Acquisition Efficiency')
        axes[1].grid(True, alpha=0.3)
        
        # 3. Success rate (high performance episodes)
        success_rates = []
        for method in methods:
            performances = self.results[method]['performance']['raw']
            success_rate = sum(p > 0.5 for p in performances) / len(performances)
            success_rates.append(success_rate)
        
        axes[2].bar(range(len(methods)), success_rates, color=colors)
        axes[2].set_xticks(range(len(methods)))
        axes[2].set_xticklabels(methods, rotation=45, ha='right')
        axes[2].set_ylabel('Success Rate')
        axes[2].set_title('High Performance Rate (>0.5)')
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle('Learning Efficiency Comparison', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.eval_dir}/plots/efficiency_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_statistical_significance(self):
        """Plot statistical significance results"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        baselines = list(self.statistical_results.keys())
        
        # 1. P-values
        p_values = [self.statistical_results[b]['p_value'] for b in baselines]
        colors = ['green' if p < 0.05 else 'red' for p in p_values]
        
        axes[0].bar(range(len(baselines)), p_values, color=colors, alpha=0.7)
        axes[0].axhline(y=0.05, color='black', linestyle='--', label='α = 0.05')
        axes[0].set_xticks(range(len(baselines)))
        axes[0].set_xticklabels(baselines, rotation=45, ha='right')
        axes[0].set_ylabel('P-value')
        axes[0].set_title('Statistical Significance Test')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Add significance stars
        for i, p in enumerate(p_values):
            if p < 0.001:
                axes[0].text(i, p + 0.01, '***', ha='center')
            elif p < 0.01:
                axes[0].text(i, p + 0.01, '**', ha='center')
            elif p < 0.05:
                axes[0].text(i, p + 0.01, '*', ha='center')
        
        # 2. Effect sizes (Cohen's d)
        effect_sizes = [self.statistical_results[b]['cohen_d'] for b in baselines]
        colors = ['green' if abs(d) > 0.8 else ('yellow' if abs(d) > 0.5 else 'lightblue') 
                 for d in effect_sizes]
        
        axes[1].bar(range(len(baselines)), effect_sizes, color=colors, alpha=0.7)
        axes[1].axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Large effect')
        axes[1].axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Medium effect')
        axes[1].axhline(y=0.2, color='blue', linestyle='--', alpha=0.5, label='Small effect')
        axes[1].set_xticks(range(len(baselines)))
        axes[1].set_xticklabels(baselines, rotation=45, ha='right')
        axes[1].set_ylabel("Cohen's d")
        axes[1].set_title('Effect Size Comparison')
        axes[1].legend(fontsize='small')
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle('Statistical Analysis Results', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.eval_dir}/plots/statistical_significance.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_radar_comparison(self):
        """Create radar chart for multi-dimensional comparison"""
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Metrics for radar chart
        metrics = ['Reward', 'Performance', 'Knowledge\nGain', 'Engagement', 'Completion\nRate', 'Efficiency']
        
        # Methods to compare (limit to top methods for clarity)
        methods_to_plot = ['Multi-Agent RL (Ours)', 'Single Agent RL', 'Adaptive Difficulty', 'Random Baseline']
        
        # Normalize metrics to 0-1 scale
        normalized_data = {}
        for method in methods_to_plot:
            if method not in self.results:
                continue
                
            # Calculate efficiency
            rewards = self.results[method]['rewards']['mean']
            steps = self.results[method]['episode_length']['mean']
            efficiency = rewards / steps if steps > 0 else 0
            
            values = [
                self.results[method]['rewards']['mean'],
                self.results[method]['performance']['mean'],
                self.results[method]['knowledge_improvement']['mean'] + 0.5,  # Shift to positive
                self.results[method]['engagement']['mean'],
                self.results[method]['completion_rate']['mean'],
                efficiency
            ]
            
            # Normalize
            max_vals = [3, 1, 1, 1, 1, 1]  # Max expected values for each metric
            normalized = [min(v/m, 1) for v, m in zip(values, max_vals)]
            normalized_data[method] = normalized
        
        # Plot
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        colors = {'Multi-Agent RL (Ours)': 'green', 'Single Agent RL': 'blue', 
                 'Adaptive Difficulty': 'orange', 'Random Baseline': 'red'}
        
        for method, values in normalized_data.items():
            values += values[:1]  # Complete the circle
            ax.plot(angles, values, 'o-', linewidth=2, label=method, 
                   color=colors.get(method, 'gray'), alpha=0.7)
            ax.fill(angles, values, alpha=0.25, color=colors.get(method, 'gray'))
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, size=10)
        ax.set_ylim(0, 1)
        ax.set_title('Multi-Dimensional Performance Comparison', size=14, y=1.08)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{self.eval_dir}/plots/radar_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def save_results(self):
        """Save all evaluation results"""
        # Save raw results
        with open(f"{self.eval_dir}/evaluation_results.json", 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {}
            for method, results in self.results.items():
                json_results[method] = {}
                for metric, values in results.items():
                    if isinstance(values, dict):
                        json_results[method][metric] = {
                            k: v.tolist() if isinstance(v, np.ndarray) else v 
                            for k, v in values.items() if k != 'raw'
                        }
                    else:
                        json_results[method][metric] = values
            
            json.dump(json_results, f, indent=2)
        
        # Save statistical results - FIXED VERSION
        with open(f"{self.eval_dir}/statistical_results.json", 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            json_stats = {}
            for key, value in self.statistical_results.items():
                json_stats[key] = {}
                for k, v in value.items():
                    # Handle different numpy types
                    if isinstance(v, (np.bool_, np.bool)):
                        json_stats[key][k] = bool(v)
                    elif isinstance(v, np.ndarray):
                        json_stats[key][k] = v.tolist()
                    elif isinstance(v, (np.float32, np.float64, np.float16)):
                        json_stats[key][k] = float(v)
                    elif isinstance(v, (np.int32, np.int64, np.int16, np.int8)):
                        json_stats[key][k] = int(v)
                    else:
                        json_stats[key][k] = v
            json.dump(json_stats, f, indent=2)
        
        print(f"✓ Results saved to {self.eval_dir}/")
    
    def print_summary(self):
        """Print evaluation summary"""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        # Performance table
        print("\nPerformance Comparison:")
        print("-"*60)
        
        # Create table
        headers = ['Method', 'Reward', 'Performance', 'Knowledge', 'Engagement']
        rows = []
        
        for method in self.results.keys():
            row = [
                method[:20],  # Truncate long names
                f"{self.results[method]['rewards']['mean']:.3f} ± {self.results[method]['rewards']['std']:.3f}",
                f"{self.results[method]['performance']['mean']:.3f}",
                f"{self.results[method]['knowledge_improvement']['mean']:.3f}",
                f"{self.results[method]['engagement']['mean']:.3f}"
            ]
            rows.append(row)
        
        # Print table
        col_widths = [20, 15, 12, 10, 10]
        
        # Headers
        header_row = ""
        for header, width in zip(headers, col_widths):
            header_row += f"{header:<{width}}"
        print(header_row)
        print("-"*sum(col_widths))
        
        # Data rows
        for row in rows:
            data_row = ""
            for item, width in zip(row, col_widths):
                data_row += f"{item:<{width}}"
            print(data_row)
        
        # Statistical significance
        print("\n" + "-"*60)
        print("Statistical Significance (vs Multi-Agent RL):")
        print("-"*60)
        
        for baseline, stats in self.statistical_results.items():
            significance = "✓ SIGNIFICANT" if stats['significant'] else "✗ Not significant"
            better = "↑ Better" if stats['better'] else "↓ Worse"
            print(f"{baseline:30} p={stats['p_value']:.4f} {significance} {better}")
            print(f"{'':30} Cohen's d={stats['cohen_d']:.3f}")
        
        print("\n" + "="*60)
        print(f"Evaluation complete! Results saved to {self.eval_dir}/")
        print("="*60)


def main():
    """Run complete evaluation"""
    evaluator = EvaluationFramework(num_eval_episodes=30)  # 30 episodes for evaluation
    results = evaluator.run_comparative_evaluation()
    
    return results


if __name__ == "__main__":
    main()