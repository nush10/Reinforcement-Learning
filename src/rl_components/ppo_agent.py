"""
PPO (Proximal Policy Optimization) Agent
This agent uses policy gradients to learn optimal teaching strategies
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical
import torch.nn.functional as F

class PolicyNetwork(nn.Module):
    """
    Neural network that decides which action to take
    Input: state (student features)
    Output: probability distribution over actions
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PolicyNetwork, self).__init__()
        # Three layer neural network
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        """Forward pass through the network"""
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        # Return probabilities using softmax
        return F.softmax(x, dim=-1)

class ValueNetwork(nn.Module):
    """
    Neural network that estimates how good a state is
    Input: state
    Output: single value (expected future reward)
    """
    def __init__(self, state_dim, hidden_dim=128):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        """Forward pass through the network"""
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class PPOAgent:
    """
    PPO Agent for learning optimal content selection policy
    """
    def __init__(self, state_dim=20, action_dim=20, lr=3e-4, gamma=0.99, eps_clip=0.2, k_epochs=4):
        """
        Initialize PPO agent
        
        Args:
            state_dim: Dimension of state space (student features)
            action_dim: Number of possible actions (content choices)
            lr: Learning rate
            gamma: Discount factor for future rewards
            eps_clip: PPO clipping parameter
            k_epochs: Number of epochs to update
        """
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        
        # Create policy and value networks
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.value = ValueNetwork(state_dim)
        
        # Old policy for PPO (used for importance sampling)
        self.policy_old = PolicyNetwork(state_dim, action_dim)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Optimizers
        self.optimizer = optim.Adam([
            {'params': self.policy.parameters(), 'lr': lr},
            {'params': self.value.parameters(), 'lr': lr}
        ])
        
        # Loss function for value network
        self.mse_loss = nn.MSELoss()
        
        # Memory for storing experiences
        self.memory = PPOMemory()
        
        # Training statistics
        self.training_step = 0
        self.episode_rewards = []
        
    def select_action(self, state):
        """
        Select an action based on current policy
        
        Args:
            state: Current state (numpy array)
            
        Returns:
            action: Selected action
            action_logprob: Log probability of the action
        """
        # Convert state to tensor
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0)
        
        # No gradient needed for action selection
        with torch.no_grad():
            # Get action probabilities from old policy
            action_probs = self.policy_old(state)
            
            # Create categorical distribution
            dist = Categorical(action_probs)
            
            # Sample action
            action = dist.sample()
            action_logprob = dist.log_prob(action)
            
        return action.item(), action_logprob.item()
    
    def evaluate(self, state, action):
        """
        Evaluate actions for PPO update
        
        Args:
            state: Batch of states
            action: Batch of actions
            
        Returns:
            action_logprobs: Log probabilities of actions
            state_values: Value estimates
            dist_entropy: Entropy of action distribution
        """
        # Get action probabilities from current policy
        action_probs = self.policy(state)
        dist = Categorical(action_probs)
        
        # Get log probabilities of taken actions
        action_logprobs = dist.log_prob(action)
        
        # Calculate entropy (for exploration)
        dist_entropy = dist.entropy()
        
        # Get state values
        state_values = self.value(state).squeeze()
        
        return action_logprobs, state_values, dist_entropy
    
    def update(self):
        """
        Update policy using PPO algorithm
        """
        # Get data from memory
        states, actions, logprobs, rewards, is_terminals = self.memory.get_batch()
        
        # Convert to tensors
        old_states = torch.FloatTensor(np.array(states))
        old_actions = torch.LongTensor(np.array(actions))
        old_logprobs = torch.FloatTensor(np.array(logprobs))
        
        # Calculate discounted rewards
        discounted_rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(rewards), reversed(is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            discounted_rewards.insert(0, discounted_reward)
        
        # Convert to tensor and normalize
        discounted_rewards = torch.FloatTensor(discounted_rewards)
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (discounted_rewards.std() + 1e-8)
        
        # PPO update for K epochs
        for _ in range(self.k_epochs):
            # Evaluate old actions with current policy
            logprobs, state_values, dist_entropy = self.evaluate(old_states, old_actions)
            
            # Calculate ratio for importance sampling
            ratios = torch.exp(logprobs - old_logprobs)
            
            # Calculate advantages
            advantages = discounted_rewards - state_values.detach()
            
            # PPO surrogate loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # Final loss
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = self.mse_loss(state_values, discounted_rewards)
            entropy_loss = -0.01 * dist_entropy.mean()  # Entropy bonus for exploration
            
            loss = policy_loss + 0.5 * value_loss + entropy_loss
            
            # Take gradient step
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.value.parameters(), 0.5)
            self.optimizer.step()
        
        # Copy new weights to old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Clear memory
        self.memory.clear()
        
        self.training_step += 1
        
        return policy_loss.item(), value_loss.item()
    
    def store_transition(self, state, action, logprob, reward, done):
        """
        Store experience in memory
        
        Args:
            state: Current state
            action: Action taken
            logprob: Log probability of action
            reward: Reward received
            done: Whether episode ended
        """
        self.memory.store(state, action, logprob, reward, done)
    
    def save(self, filepath):
        """Save model to file"""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'value_state_dict': self.value.state_dict(),
            'policy_old_state_dict': self.policy_old.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_step': self.training_step
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from file"""
        checkpoint = torch.load(filepath)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.value.load_state_dict(checkpoint['value_state_dict'])
        self.policy_old.load_state_dict(checkpoint['policy_old_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_step = checkpoint['training_step']
        print(f"Model loaded from {filepath}")

class PPOMemory:
    """
    Memory buffer for storing experiences
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
    
    def store(self, state, action, logprob, reward, done):
        """Store a single transition"""
        self.states.append(state)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.is_terminals.append(done)
    
    def get_batch(self):
        """Get all stored experiences"""
        return self.states, self.actions, self.logprobs, self.rewards, self.is_terminals
    
    def clear(self):
        """Clear memory"""
        self.states.clear()
        self.actions.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.is_terminals.clear()
    
    def __len__(self):
        """Get memory size"""
        return len(self.states)