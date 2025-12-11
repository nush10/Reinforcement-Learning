"""
Training Pipeline for Multi-Agent RL Tutorial System
Main training loop with metrics tracking and checkpointing
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from tqdm import tqdm
import json
import time
from datetime import datetime
from collections import deque
import matplotlib.pyplot as plt
import seaborn as sns

from environment.tutorial_environment import TutorialEnvironment
from agents.multi_agent_system import MultiAgentOrchestrator

# Set style for plots
sns.set_style("whitegrid")

class TrainingPipeline:
    """
    Complete training pipeline for multi-agent RL system
    """
    def __init__(self, config=None):
        """
        Initialize training pipeline
        
        Args:
            config: Training configuration dictionary
        """
        # Default configuration
        default_config = {
            'num_episodes': 1000,
            'max_steps_per_episode': 100,
            'num_students': 100,
            'num_topics': 10,
            'num_contents': 20,
            'save_frequency': 100,
            'eval_frequency': 50,
            'eval_episodes': 10,
            'learning_rate': 3e-4,
            'batch_size': 32,
            'verbose': True
        }
        
        # Merge with provided config
        self.config = default_config
        if config:
            self.config.update(config)
        
        # Create environment
        self.env = TutorialEnvironment(
            num_students=self.config['num_students'],
            num_topics=self.config['num_topics'],
            num_contents=self.config['num_contents']
        )
        
        # Create multi-agent orchestrator
        self.orchestrator = MultiAgentOrchestrator()
        
        # Metrics tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.student_performances = []
        self.learning_curves = {
            'content_agent': [],
            'assessment_agent': []
        }
        
        # Evaluation metrics
        self.eval_rewards = []
        self.eval_performances = []
        
        # Moving averages for smooth tracking
        self.reward_window = deque(maxlen=100)
        self.performance_window = deque(maxlen=100)
        
        # Training statistics
        self.start_time = None
        self.best_reward = -float('inf')
        self.best_episode = 0
        
        # Create directories for saving
        self.create_directories()
    
    def create_directories(self):
        """Create necessary directories for saving results"""
        directories = [
            'checkpoints',
            'results',
            'results/plots',
            'results/metrics',
            'results/logs'
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        
        # Create unique run directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = f"results/run_{timestamp}"
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(f"{self.run_dir}/plots", exist_ok=True)
    
    def train(self):
        """
        Main training loop
        """
        print("=" * 60)
        print("Starting Multi-Agent RL Training")
        print(f"Configuration: {json.dumps(self.config, indent=2)}")
        print("=" * 60)
        
        self.start_time = time.time()
        
        # Progress bar
        progress_bar = tqdm(range(self.config['num_episodes']), desc="Training Episodes")
        
        for episode in progress_bar:
            # Run one episode
            episode_reward, episode_length, episode_performance = self.run_episode()
            
            # Store metrics
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            self.student_performances.append(episode_performance)
            
            # Update moving averages
            self.reward_window.append(episode_reward)
            self.performance_window.append(episode_performance)
            
            # Update progress bar
            avg_reward = np.mean(self.reward_window)
            avg_performance = np.mean(self.performance_window)
            progress_bar.set_postfix({
                'Reward': f'{episode_reward:.3f}',
                'Avg(100)': f'{avg_reward:.3f}',
                'Perf': f'{avg_performance:.3f}'
            })
            
            # Check if best model
            if episode_reward > self.best_reward:
                self.best_reward = episode_reward
                self.best_episode = episode
                if episode > 50:  # Don't save very early models
                    self.save_best_model()
            
            # Periodic evaluation
            if (episode + 1) % self.config['eval_frequency'] == 0:
                self.evaluate(episode)
            
            # Periodic checkpoint
            if (episode + 1) % self.config['save_frequency'] == 0:
                self.save_checkpoint(episode)
                self.plot_training_curves(episode)
            
            # Log progress
            if self.config['verbose'] and (episode + 1) % 10 == 0:
                self.log_progress(episode)
        
        # Final evaluation and saving
        print("\n" + "=" * 60)
        print("Training Completed!")
        self.final_evaluation()
        self.save_final_results()
        self.generate_summary_report()
        
        return self.get_training_results()
    
    def run_episode(self):
        """
        Run a single training episode
        
        Returns:
            episode_reward: Total reward for the episode
            episode_length: Number of steps in the episode
            avg_performance: Average student performance
        """
        # Reset environment
        state = self.env.reset()
        
        # Episode tracking
        episode_reward = 0
        episode_length = 0
        performances = []
        
        # Experience buffers for agents
        content_experiences = []
        assessment_experiences = []
        
        done = False
        while not done and episode_length < self.config['max_steps_per_episode']:
            # Get coordinated actions from orchestrator
            actions = self.orchestrator.coordinate_action(state)
            
            # Execute in environment
            next_state, reward, done, info = self.env.step(actions)
            
            # Store experiences for each agent
            if 'content_log_prob' in actions:
                content_experiences.append({
                    'state': state,
                    'action': actions['content_id'],
                    'log_prob': actions['content_log_prob'],
                    'reward': reward,
                    'done': done
                })
            
            assessment_experiences.append({
                'state': state,
                'action': actions['assessment_type'],
                'reward': reward,
                'next_state': next_state,
                'done': done
            })
            
            # Track metrics
            episode_reward += reward
            performances.append(info['performance']['score'])
            
            # Update state
            state = next_state
            episode_length += 1
        
        # Update agents with collected experiences
        experiences = {
            'content': content_experiences,
            'assessment': assessment_experiences
        }
        self.orchestrator.update_agents(experiences)
        
        # Calculate average performance
        avg_performance = np.mean(performances) if performances else 0
        
        return episode_reward, episode_length, avg_performance
    
    def evaluate(self, episode):
        """
        Evaluate current policy without exploration
        
        Args:
            episode: Current episode number
        """
        print(f"\n--- Evaluation at Episode {episode + 1} ---")
        
        # Set to evaluation mode
        self.orchestrator.set_training(False)
        
        eval_rewards = []
        eval_performances = []
        eval_lengths = []
        
        for eval_ep in range(self.config['eval_episodes']):
            state = self.env.reset()
            episode_reward = 0
            episode_length = 0
            performances = []
            
            done = False
            while not done and episode_length < self.config['max_steps_per_episode']:
                # Get actions without exploration
                actions = self.orchestrator.coordinate_action(state)
                
                # Execute in environment
                next_state, reward, done, info = self.env.step(actions)
                
                episode_reward += reward
                performances.append(info['performance']['score'])
                
                state = next_state
                episode_length += 1
            
            eval_rewards.append(episode_reward)
            eval_performances.append(np.mean(performances))
            eval_lengths.append(episode_length)
        
        # Back to training mode
        self.orchestrator.set_training(True)
        
        # Store evaluation results
        eval_result = {
            'episode': episode + 1,
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_performance': np.mean(eval_performances),
            'std_performance': np.std(eval_performances),
            'mean_length': np.mean(eval_lengths)
        }
        
        self.eval_rewards.append(eval_result['mean_reward'])
        self.eval_performances.append(eval_result['mean_performance'])
        
        print(f"  Eval Reward: {eval_result['mean_reward']:.3f} ± {eval_result['std_reward']:.3f}")
        print(f"  Eval Performance: {eval_result['mean_performance']:.3f} ± {eval_result['std_performance']:.3f}")
        print(f"  Avg Episode Length: {eval_result['mean_length']:.1f}")
        
        return eval_result
    
    def save_checkpoint(self, episode):
        """Save training checkpoint"""
        checkpoint_path = f"checkpoints/checkpoint_ep{episode + 1}"
        
        # Save orchestrator models
        self.orchestrator.save(checkpoint_path)
        
        # Save training state
        training_state = {
            'episode': episode + 1,
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'student_performances': self.student_performances,
            'eval_rewards': self.eval_rewards,
            'eval_performances': self.eval_performances,
            'config': self.config,
            'best_reward': self.best_reward,
            'best_episode': self.best_episode
        }
        
        torch.save(training_state, f"{checkpoint_path}_training.pt")
        print(f"\nCheckpoint saved at episode {episode + 1}")
    
    def save_best_model(self):
        """Save the best model so far"""
        best_path = "checkpoints/best_model"
        self.orchestrator.save(best_path)
        
        # Save info about best model
        best_info = {
            'episode': self.best_episode,
            'reward': self.best_reward,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(f"{best_path}_info.json", 'w') as f:
            json.dump(best_info, f, indent=2)
    
    def plot_training_curves(self, episode):
        """Generate and save training plots"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards, alpha=0.3, color='blue', label='Episode Reward')
        if len(self.episode_rewards) > 100:
            # Moving average
            moving_avg = np.convolve(self.episode_rewards, np.ones(100)/100, mode='valid')
            axes[0, 0].plot(range(99, len(self.episode_rewards)), moving_avg, 
                          color='red', linewidth=2, label='Moving Avg (100)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Training Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Student performance
        axes[0, 1].plot(self.student_performances, alpha=0.3, color='green', label='Performance')
        if len(self.student_performances) > 100:
            moving_avg = np.convolve(self.student_performances, np.ones(100)/100, mode='valid')
            axes[0, 1].plot(range(99, len(self.student_performances)), moving_avg,
                          color='darkgreen', linewidth=2, label='Moving Avg (100)')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Performance Score')
        axes[0, 1].set_title('Student Performance')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Episode lengths
        axes[1, 0].plot(self.episode_lengths, alpha=0.5, color='purple')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Episode Length')
        axes[1, 0].set_title('Episode Duration')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Evaluation results
        if self.eval_rewards:
            eval_episodes = list(range(self.config['eval_frequency'], 
                                      len(self.eval_rewards) * self.config['eval_frequency'] + 1, 
                                      self.config['eval_frequency']))
            axes[1, 1].plot(eval_episodes, self.eval_rewards, 
                          marker='o', color='red', label='Eval Reward')
            axes[1, 1].plot(eval_episodes, self.eval_performances, 
                          marker='s', color='green', label='Eval Performance')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].set_title('Evaluation Metrics')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'Training Progress - Episode {episode + 1}', fontsize=16)
        plt.tight_layout()
        
        # Save plot
        plt.savefig(f"{self.run_dir}/plots/training_curves_ep{episode + 1}.png", dpi=100, bbox_inches='tight')
        plt.savefig(f"results/plots/latest_training_curves.png", dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"Training plots saved for episode {episode + 1}")
    
    def log_progress(self, episode):
        """Log training progress to file"""
        elapsed_time = time.time() - self.start_time
        hours = elapsed_time // 3600
        minutes = (elapsed_time % 3600) // 60
        
        log_entry = {
            'episode': episode + 1,
            'elapsed_time': f"{int(hours)}h {int(minutes)}m",
            'avg_reward_100': np.mean(self.reward_window),
            'avg_performance_100': np.mean(self.performance_window),
            'best_reward': self.best_reward,
            'best_episode': self.best_episode
        }
        
        # Write to log file
        log_file = f"{self.run_dir}/training_log.json"
        
        # Read existing logs
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                logs = json.load(f)
        else:
            logs = []
        
        logs.append(log_entry)
        
        with open(log_file, 'w') as f:
            json.dump(logs, f, indent=2)
    
    def final_evaluation(self):
        """Perform comprehensive final evaluation"""
        print("\n" + "=" * 60)
        print("Final Evaluation on 50 Episodes")
        print("=" * 60)
        
        self.orchestrator.set_training(False)
        
        final_rewards = []
        final_performances = []
        final_lengths = []
        student_improvements = []
        
        for _ in tqdm(range(50), desc="Final Evaluation"):
            state = self.env.reset()
            initial_knowledge = self.env.current_student.knowledge_level
            
            episode_reward = 0
            episode_length = 0
            performances = []
            
            done = False
            while not done and episode_length < self.config['max_steps_per_episode']:
                actions = self.orchestrator.coordinate_action(state)
                next_state, reward, done, info = self.env.step(actions)
                
                episode_reward += reward
                performances.append(info['performance']['score'])
                
                state = next_state
                episode_length += 1
            
            # Calculate improvement
            final_knowledge = self.env.current_student.knowledge_level
            improvement = final_knowledge - initial_knowledge
            
            final_rewards.append(episode_reward)
            final_performances.append(np.mean(performances))
            final_lengths.append(episode_length)
            student_improvements.append(improvement)
        
        # Calculate statistics
        results = {
            'mean_reward': np.mean(final_rewards),
            'std_reward': np.std(final_rewards),
            'mean_performance': np.mean(final_performances),
            'std_performance': np.std(final_performances),
            'mean_length': np.mean(final_lengths),
            'mean_improvement': np.mean(student_improvements),
            'std_improvement': np.std(student_improvements)
        }
        
        print(f"\nFinal Results:")
        print(f"  Reward: {results['mean_reward']:.3f} ± {results['std_reward']:.3f}")
        print(f"  Performance: {results['mean_performance']:.3f} ± {results['std_performance']:.3f}")
        print(f"  Knowledge Improvement: {results['mean_improvement']:.3f} ± {results['std_improvement']:.3f}")
        print(f"  Average Episode Length: {results['mean_length']:.1f}")
        
        # Save final results
        with open(f"{self.run_dir}/final_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def save_final_results(self):
        """Save all final results and metrics"""
        # Create comprehensive results dictionary
        results = {
            'config': self.config,
            'training_time': time.time() - self.start_time,
            'best_episode': self.best_episode,
            'best_reward': self.best_reward,
            'final_episode_reward': self.episode_rewards[-1] if self.episode_rewards else 0,
            'final_avg_reward_100': np.mean(self.reward_window),
            'final_avg_performance_100': np.mean(self.performance_window),
            'total_episodes': len(self.episode_rewards),
            'episode_rewards': self.episode_rewards,
            'student_performances': self.student_performances,
            'eval_rewards': self.eval_rewards,
            'eval_performances': self.eval_performances
        }
        
        # Save to file
        with open(f"{self.run_dir}/complete_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nAll results saved to {self.run_dir}/")
    
    def generate_summary_report(self):
        """Generate a summary report of training"""
        elapsed_time = time.time() - self.start_time
        hours = elapsed_time // 3600
        minutes = (elapsed_time % 3600) // 60
        
        report = f"""
{'=' * 60}
TRAINING SUMMARY REPORT
{'=' * 60}

Training Configuration:
- Episodes: {self.config['num_episodes']}
- Students: {self.config['num_students']}
- Topics: {self.config['num_topics']}
- Contents: {self.config['num_contents']}

Training Duration: {int(hours)}h {int(minutes)}m

Best Performance:
- Best Episode: {self.best_episode}
- Best Reward: {self.best_reward:.3f}

Final Performance (Last 100 episodes):
- Average Reward: {np.mean(self.reward_window):.3f}
- Average Student Performance: {np.mean(self.performance_window):.3f}

Learning Progress:
- Initial Reward (First 10 eps): {np.mean(self.episode_rewards[:10]):.3f}
- Final Reward (Last 10 eps): {np.mean(self.episode_rewards[-10:]):.3f}
- Improvement: {(np.mean(self.episode_rewards[-10:]) - np.mean(self.episode_rewards[:10])):.3f}

Files Saved:
- Best Model: checkpoints/best_model_*
- Final Checkpoint: checkpoints/checkpoint_ep{len(self.episode_rewards)}_*
- Training Curves: {self.run_dir}/plots/
- Complete Results: {self.run_dir}/complete_results.json

{'=' * 60}
        """
        
        print(report)
        
        # Save report to file
        with open(f"{self.run_dir}/summary_report.txt", 'w') as f:
            f.write(report)
        
        return report
    
    def get_training_results(self):
        """Get training results dictionary"""
        return {
            'episode_rewards': self.episode_rewards,
            'student_performances': self.student_performances,
            'eval_rewards': self.eval_rewards,
            'eval_performances': self.eval_performances,
            'best_episode': self.best_episode,
            'best_reward': self.best_reward,
            'config': self.config
        }


def main():
    """Main training function"""
    # Training configuration
    config = {
        'num_episodes': 500,  # Reduced for initial testing
        'max_steps_per_episode': 50,
        'num_students': 50,
        'num_topics': 10,
        'num_contents': 20,
        'save_frequency': 100,
        'eval_frequency': 50,
        'eval_episodes': 5,
        'verbose': True
    }
    
    # Create and run training pipeline
    pipeline = TrainingPipeline(config)
    results = pipeline.train()
    
    print("\nTraining Complete!")
    print(f"Best reward achieved: {results['best_reward']:.3f} at episode {results['best_episode']}")
    
    return results


if __name__ == "__main__":
    main()