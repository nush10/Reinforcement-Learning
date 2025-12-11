# Test DQN agent
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_components.dqn_agent import DQNAgent
from environment.tutorial_environment import TutorialEnvironment
import numpy as np

# Create environment and agent
env = TutorialEnvironment(num_students=10)
agent = DQNAgent(state_dim=20, action_dim=20)

# Test one episode
state = env.reset()
total_reward = 0

for step in range(20):  # 20 steps for testing
    # Agent selects action
    action = agent.select_action(state, training=True)
    
    # Environment step
    next_state, reward, done, info = env.step(action)
    
    # Store in memory
    agent.store_transition(state, action, reward, next_state, done)
    
    # Update agent (if enough experiences)
    loss = agent.update()
    
    total_reward += reward
    state = next_state
    
    if done:
        break

print(f"Test completed!")
print(f"Total reward: {total_reward:.3f}")
print(f"Memory size: {len(agent.memory)}")
print(f"Epsilon: {agent.epsilon:.3f}")
if agent.losses:
    print(f"Average loss: {np.mean(agent.losses):.3f}")