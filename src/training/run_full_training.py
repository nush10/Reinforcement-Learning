# Full training run
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.train import TrainingPipeline

# Full training configuration
config = {
    'num_episodes': 200,  # More episodes for better learning
    'max_steps_per_episode': 50,
    'num_students': 30,
    'num_topics': 10,
    'num_contents': 20,
    'save_frequency': 50,
    'eval_frequency': 25,
    'eval_episodes': 5,
    'verbose': True
}

print("Starting full training run...")
print("This will take approximately 5-10 minutes...\n")

pipeline = TrainingPipeline(config)
results = pipeline.train()

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print(f"Best reward: {results['best_reward']:.3f}")
print(f"Final average (last 20): {sum(results['episode_rewards'][-20:])/20:.3f}")

# Now generate visualizations
print("\nGenerating visualizations...")
from experiments.visualization import ResultsVisualizer

visualizer = ResultsVisualizer()
visualizer.create_comprehensive_plots()

print("\n✅ Everything complete! Check:")
print("  - results/ folder for plots")
print("  - checkpoints/ folder for saved models")