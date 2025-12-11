# Run comparative evaluation
import sys
import os

# Add the src directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
sys.path.insert(0, src_dir)

# Now import from experiments folder
from experiments.evaluation import EvaluationFramework

print("Starting Comparative Evaluation")
print("This will compare your multi-agent system with baselines...")
print("-" * 60)

# Run evaluation with 20 episodes per method (for speed)
evaluator = EvaluationFramework(num_eval_episodes=20)
results = evaluator.run_comparative_evaluation()

print("\n✅ Evaluation Complete!")
print("Check the results folder for:")
print("  - Comparison plots")
print("  - Statistical analysis")
print("  - Performance metrics")