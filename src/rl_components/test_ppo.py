# Test PPO agent
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_components.ppo_agent import PPOAgent
from environment.tutorial_environment import TutorialEnvironment
import numpy as np

# Create environment and agent
env = TutorialEnvironment(num_students=10)
agent = PPOAgent(state_dim=20, action_dim=20)

# Test one episode
state = env.reset()
total_reward = 0

for step in range(10):  # Just 10 steps for testing
    # Agent selects action
    action, log_prob = agent.select_action(state)
    
    # Environment step
    next_state, reward, done, info = env.step(action)
    
    # Store in memory
    agent.store_transition(state, action, log_prob, reward, done)
    
    total_reward += reward
    state = next_state
    
    if done:
        break

print(f"Test completed!")
print(f"Total reward: {total_reward:.3f}")
print(f"Memory size: {len(agent.memory)}")

# Test update (only if we have enough data)
if len(agent.memory) > 0:
    policy_loss, value_loss = agent.update()
    print(f"Policy loss: {policy_loss:.3f}, Value loss: {value_loss:.3f}")