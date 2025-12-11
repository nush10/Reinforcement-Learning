# Test the environment
from tutorial_environment import TutorialEnvironment

# Create environment
env = TutorialEnvironment(num_students=10)

# Reset to start a new episode
state = env.reset()
print(f"State shape: {state.shape}")
print(f"State example: {state[:5]}")  # First 5 values

# Take a random action
action = {'content_id': 0, 'difficulty_adjustment': 0}
next_state, reward, done, info = env.step(action)

print(f"\nReward: {reward:.3f}")
print(f"Done: {done}")
print(f"Student performance: {info['performance']['score']:.3f}")