# Test Multi-Agent System
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.multi_agent_system import MultiAgentOrchestrator
from environment.tutorial_environment import TutorialEnvironment
import numpy as np

# Create environment and orchestrator
env = TutorialEnvironment(num_students=10)
orchestrator = MultiAgentOrchestrator()

# Test coordination
state = env.reset()
print(f"Initial state shape: {state.shape}")

# Get coordinated action
actions = orchestrator.coordinate_action(state)
print(f"\nCoordinated actions:")
print(f"  Content ID: {actions['content_id']}")
print(f"  Assessment Type: {actions['assessment_type']}")
print(f"  Difficulty Adjustment: {actions['difficulty_adjustment']:.3f}")
print(f"  Coordination Weights: {actions['coordination_weights']}")

# Test a few steps
total_reward = 0
for step in range(5):
    actions = orchestrator.coordinate_action(state)
    next_state, reward, done, info = env.step(actions)
    total_reward += reward
    state = next_state
    
    if done:
        break

print(f"\nTotal reward from 5 steps: {total_reward:.3f}")
print(f"Coordination history length: {len(orchestrator.coordination_history)}")

print("\nMulti-Agent System test completed successfully!")