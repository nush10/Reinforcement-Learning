# Quick test of training pipeline
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.train import TrainingPipeline

# Test with very small config
test_config = {
    'num_episodes': 10,  # Just 10 episodes for testing
    'max_steps_per_episode': 20,
    'num_students': 5,
    'save_frequency': 5,
    'eval_frequency': 5,
    'eval_episodes': 2,
    'verbose': True
}

print("Testing training pipeline with 10 episodes...")
pipeline = TrainingPipeline(test_config)
results = pipeline.train()

print(f"\nTest completed!")
print(f"Episodes trained: {len(results['episode_rewards'])}")
print(f"Final reward: {results['episode_rewards'][-1]:.3f}")