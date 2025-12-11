"""
DQN (Deep Q-Network) Agent with Prioritized Experience Replay
This agent learns Q-values to select optimal actions
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import torch.nn.functional as F

class QNetwork(nn.Module):
    """
    Neural network that estimates Q-values for each action
    Input: state
    Output: Q-value for each possible action
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, action_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        """Forward pass through the network"""
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x

class PrioritizedReplayBuffer:
    """
    Experience replay buffer with prioritization
    Important experiences are sampled more frequently
    """
    def __init__(self, capacity=10000, alpha=0.6, beta=0.4):
        """
        Initialize prioritized replay buffer
        
        Args:
            capacity: Maximum number of experiences to store
            alpha: How much prioritization to use (0 = uniform, 1 = full prioritization)
            beta: Importance sampling weight (increases from 0.4 to 1)
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = 0.001
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0
        
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer with maximum priority"""
        experience = (state, action, reward, next_state, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        
        # New experiences get maximum priority
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size):
        """
        Sample batch of experiences based on priorities
        
        Returns:
            batch: List of experiences
            weights: Importance sampling weights
            indices: Indices of sampled experiences
        """
        if len(self.buffer) == 0:
            return [], [], []
        
        # Calculate sampling probabilities
        priorities = self.priorities[:len(self.buffer)]
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on priorities
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        # Get experiences
        batch = [self.buffer[idx] for idx in indices]
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize weights
        
        # Increase beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return batch, weights, indices
    
    def update_priorities(self, indices, td_errors):
        """Update priorities based on TD errors"""
        for idx, td_error in zip(indices, td_errors):
            priority = abs(td_error) + 1e-6  # Small constant to avoid zero priority
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    """
    DQN Agent for learning optimal assessment strategies
    """
    def __init__(self, state_dim=20, action_dim=20, lr=1e-3, gamma=0.99, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        """
        Initialize DQN agent
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of possible actions
            lr: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: How fast to reduce exploration
            epsilon_min: Minimum exploration rate
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Neural networks
        self.q_network = QNetwork(state_dim, action_dim)
        self.target_network = QNetwork(state_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Replay buffer
        self.memory = PrioritizedReplayBuffer(capacity=10000)
        self.batch_size = 32
        
        # Training statistics
        self.training_step = 0
        self.update_target_every = 100
        self.losses = []
        
    def select_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state
            training: Whether in training mode (use exploration)
            
        Returns:
            action: Selected action
        """
        # Epsilon-greedy exploration
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        # Convert state to tensor
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0)
        
        # Get Q-values
        with torch.no_grad():
            q_values = self.q_network(state)
            action = q_values.argmax(dim=1).item()
        
        return action
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.push(state, action, reward, next_state, done)
    
    def update(self):
        """
        Train the Q-network using experiences from replay buffer
        
        Returns:
            loss: Training loss (None if not enough experiences)
        """
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample batch from memory
        batch, weights, indices = self.memory.sample(self.batch_size)
        if len(batch) == 0:
            return None
        
        # Unpack batch
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        weights = torch.FloatTensor(weights)
        
        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Next Q-values from target network (Double DQN)
        with torch.no_grad():
            # Select actions using current network
            next_actions = self.q_network(next_states).argmax(dim=1)
            # Evaluate using target network
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        # Calculate TD errors for priority update
        td_errors = (current_q_values - target_q_values).detach().cpu().numpy()
        
        # Update priorities in replay buffer
        self.memory.update_priorities(indices, td_errors)
        
        # Calculate weighted loss
        loss = (weights * F.mse_loss(current_q_values, target_q_values, reduction='none')).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.update_target_every == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        # Store loss
        self.losses.append(loss.item())
        
        return loss.item()
    
    def get_q_values(self, state):
        """Get Q-values for a state (useful for debugging)"""
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.q_network(state)
        
        return q_values.squeeze().numpy()
    
    def save(self, filepath):
        """Save model to file"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step
        }, filepath)
        print(f"DQN model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from file"""
        checkpoint = torch.load(filepath)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']
        print(f"DQN model loaded from {filepath}")

class DuelingDQN(QNetwork):
    """
    Dueling DQN architecture (optional advanced version)
    Separates value and advantage streams
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__(state_dim, action_dim, hidden_dim)
        
        # Replace final layer with value and advantage streams
        self.fc4 = None  # Remove original output layer
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
    
    def forward(self, x):
        """Forward pass with dueling architecture"""
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        
        # Split into value and advantage
        value = self.value_stream(x)
        advantage = self.advantage_stream(x)
        
        # Combine (Q = V + A - mean(A))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values