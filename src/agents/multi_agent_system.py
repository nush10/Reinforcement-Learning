"""
Multi-Agent System for Coordinated Learning
Coordinates PPO and DQN agents for optimal teaching
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Any, Tuple
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_components.ppo_agent import PPOAgent
from rl_components.dqn_agent import DQNAgent

class CommunicationNetwork(nn.Module):
    """
    Neural network for inter-agent communication
    Allows agents to share information
    """
    def __init__(self, input_dim=64, hidden_dim=128, output_dim=32):
        super(CommunicationNetwork, self).__init__()
        
        # Encoder for processing messages
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Attention mechanism for message routing
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.1
        )
        
        # Decoder for generating output messages
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, messages):
        """
        Process messages between agents
        
        Args:
            messages: Dictionary of messages from each agent
            
        Returns:
            processed_messages: Processed messages for each agent
        """
        # Encode all messages
        encoded = []
        for agent_id, message in messages.items():
            if torch.is_tensor(message):
                encoded_msg = self.encoder(message)
            else:
                encoded_msg = self.encoder(torch.FloatTensor(message))
            encoded.append(encoded_msg)
        
        if not encoded:
            return {}
        
        # Stack messages for attention
        message_tensor = torch.stack(encoded)
        
        # Apply self-attention
        attended, _ = self.attention(
            message_tensor,
            message_tensor,
            message_tensor
        )
        
        # Decode messages
        processed = {}
        agent_ids = list(messages.keys())
        for i, agent_id in enumerate(agent_ids):
            processed[agent_id] = self.decoder(attended[i])
        
        return processed

class MetaController(nn.Module):
    """
    Meta-learning controller for system-wide coordination
    """
    def __init__(self, state_dim=20, hidden_dim=128):
        super(MetaController, self).__init__()
        
        # Network for processing global state
        self.state_processor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Network for action coordination
        self.action_coordinator = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)  # 3 coordination weights
        )
        
        # Task embedding for meta-learning
        self.task_embeddings = nn.Embedding(10, 32)  # 10 different task types
        
    def forward(self, state, agent_features):
        """
        Generate coordination signals
        
        Args:
            state: Global state
            agent_features: Features from individual agents
            
        Returns:
            coordination_weights: Weights for combining agent actions
        """
        # Process state
        state_features = self.state_processor(state)
        
        # Combine with agent features
        combined = torch.cat([state_features, agent_features], dim=-1)
        
        # Generate coordination weights
        weights = self.action_coordinator(combined)
        weights = F.softmax(weights, dim=-1)
        
        return weights

class ContentAgent:
    """
    Agent responsible for content selection using PPO
    """
    def __init__(self, state_dim=20, action_dim=20):
        self.agent = PPOAgent(state_dim, action_dim)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.role = "content_selection"
        
    def generate_message(self, state):
        """Generate message for other agents"""
        # Use hidden features from PPO network as message
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            # Get features from first layer of policy network
            features = F.relu(self.agent.policy.fc1(state_tensor))
        return features.squeeze().numpy()[:64]  # Return first 64 features
    
    def act(self, state, messages=None):
        """Select content based on state and messages"""
        # Enhance state with message information if available
        if messages and 'assessment' in messages:
            # Concatenate assessment feedback to state
            assessment_msg = messages['assessment']
            if torch.is_tensor(assessment_msg):
                assessment_msg = assessment_msg.detach().numpy()
            enhanced_state = np.concatenate([
                state[:16],  # Keep most of original state
                assessment_msg[:4]  # Add key assessment features
            ])
        else:
            enhanced_state = state
        
        # Use PPO to select action
        action, log_prob = self.agent.select_action(enhanced_state)
        
        return {
            'action': action,
            'log_prob': log_prob,
            'type': 'content'
        }

class AssessmentAgent:
    """
    Agent responsible for assessment strategy using DQN
    """
    def __init__(self, state_dim=20, action_dim=10):
        self.agent = DQNAgent(state_dim, action_dim)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.role = "assessment_strategy"
        
    def generate_message(self, state):
        """Generate message about assessment results"""
        # Get Q-values as indication of assessment confidence
        q_values = self.agent.get_q_values(state)
        
        # Create message with assessment insights
        message = np.zeros(64)
        message[:self.action_dim] = q_values  # Q-values
        message[self.action_dim] = q_values.max()  # Best Q-value
        message[self.action_dim + 1] = q_values.std()  # Uncertainty
        
        return message
    
    def act(self, state, messages=None):
        """Select assessment strategy"""
        # Enhance state with content information if available
        if messages and 'content' in messages:
            content_msg = messages['content']
            if torch.is_tensor(content_msg):
                content_msg = content_msg.detach().numpy()
            enhanced_state = np.concatenate([
                state[:16],
                content_msg[:4]
            ])
        else:
            enhanced_state = state
        
        # Use DQN to select action
        action = self.agent.select_action(enhanced_state, training=True)
        
        return {
            'action': action,
            'type': 'assessment'
        }

class MultiAgentOrchestrator:
    """
    Main orchestrator that coordinates multiple agents
    """
    def __init__(self):
        # Initialize specialized agents
        self.content_agent = ContentAgent(state_dim=20, action_dim=20)
        self.assessment_agent = AssessmentAgent(state_dim=20, action_dim=10)
        
        # Communication network
        self.comm_network = CommunicationNetwork()
        self.comm_optimizer = torch.optim.Adam(
            self.comm_network.parameters(), 
            lr=1e-4
        )
        
        # Meta-controller
        self.meta_controller = MetaController()
        self.meta_optimizer = torch.optim.Adam(
            self.meta_controller.parameters(),
            lr=1e-4
        )
        
        # Coordination statistics
        self.coordination_history = []
        self.agent_contributions = {
            'content': [],
            'assessment': []
        }
        
        # Training mode
        self.training = True
        
    def coordinate_action(self, state):
        """
        Coordinate actions across all agents
        
        Args:
            state: Global environment state
            
        Returns:
            coordinated_actions: Dictionary of actions from each agent
        """
        # Step 1: Each agent generates initial message
        messages = {
            'content': self.content_agent.generate_message(state),
            'assessment': self.assessment_agent.generate_message(state)
        }
        
        # Step 2: Process messages through communication network
        if self.training:
            processed_messages = self.comm_network(messages)
        else:
            with torch.no_grad():
                processed_messages = self.comm_network(messages)
        
        # Step 3: Agents make decisions with processed messages
        content_decision = self.content_agent.act(state, processed_messages)
        assessment_decision = self.assessment_agent.act(state, processed_messages)
        
        # Step 4: Meta-controller coordinates final actions
        agent_features = torch.cat([
            torch.FloatTensor(messages['content'][:64]),
            torch.FloatTensor(messages['assessment'][:64])
        ])
        
        if self.training:
            coord_weights = self.meta_controller(
                torch.FloatTensor(state),
                agent_features
            )
        else:
            with torch.no_grad():
                coord_weights = self.meta_controller(
                    torch.FloatTensor(state),
                    agent_features
                )
        
        # Step 5: Create final coordinated action
        coordinated_actions = {
            'content_id': content_decision['action'],
            'assessment_type': assessment_decision['action'],
            'difficulty_adjustment': float(coord_weights[0] - 0.5),  # -0.5 to 0.5
            'coordination_weights': coord_weights.detach().numpy()
        }
        
        # Store for learning
        if 'log_prob' in content_decision:
            coordinated_actions['content_log_prob'] = content_decision['log_prob']
        
        # Record coordination
        self.coordination_history.append({
            'state': state,
            'actions': coordinated_actions,
            'messages': messages,
            'weights': coord_weights.detach().numpy() if torch.is_tensor(coord_weights) else coord_weights
        })
        
        return coordinated_actions
    
    def update_agents(self, experiences):
        """
        Update all agents based on experiences
        
        Args:
            experiences: Dictionary of experiences for each agent
        """
        # Update content agent (PPO)
        if 'content' in experiences:
            for exp in experiences['content']:
                self.content_agent.agent.store_transition(
                    exp['state'],
                    exp['action'],
                    exp['log_prob'],
                    exp['reward'],
                    exp['done']
                )
            
            # PPO update when enough experiences
            if len(self.content_agent.agent.memory) >= 32:
                policy_loss, value_loss = self.content_agent.agent.update()
                self.agent_contributions['content'].append({
                    'policy_loss': policy_loss,
                    'value_loss': value_loss
                })
        
        # Update assessment agent (DQN)
        if 'assessment' in experiences:
            for exp in experiences['assessment']:
                self.assessment_agent.agent.store_transition(
                    exp['state'],
                    exp['action'],
                    exp['reward'],
                    exp['next_state'],
                    exp['done']
                )
                
                # DQN updates every step
                loss = self.assessment_agent.agent.update()
                if loss is not None:
                    self.agent_contributions['assessment'].append(loss)
        
        # Update communication network
        self.update_communication_network()
        
        # Update meta-controller
        self.update_meta_controller()
    
    def update_communication_network(self):
        """Update the communication network based on coordination history"""
        if len(self.coordination_history) < 10:
            return
        
        # Simple supervised learning on successful coordinations
        recent_history = self.coordination_history[-10:]
        
        # Create training batch
        messages_batch = []
        target_batch = []
        
        for entry in recent_history:
            messages_batch.append(entry['messages'])
            # Use coordination weights as target (simplified)
            target_batch.append(entry['weights'])
        
        # Training step (simplified)
        self.comm_optimizer.zero_grad()
        
        # Process messages
        processed = self.comm_network(messages_batch[0])
        
        # Simple MSE loss on coordination quality
        if processed:
            loss = F.mse_loss(
                torch.cat([processed[k] for k in processed.keys()])[:3],
                torch.FloatTensor(target_batch[0])
            )
            
            loss.backward()
            self.comm_optimizer.step()
    
    def update_meta_controller(self):
        """Update meta-controller based on system performance"""
        if len(self.coordination_history) < 10:
            return
        
        # Use recent coordination history
        recent_history = self.coordination_history[-10:]
        
        # Simple update based on coordination quality
        self.meta_optimizer.zero_grad()
        
        # Placeholder for meta-learning update
        # In full implementation, this would involve:
        # 1. Evaluating coordination quality
        # 2. Computing meta-gradients
        # 3. Updating meta-parameters
        
    def distribute_rewards(self, global_reward, action_contributions):
        """
        Distribute global reward to individual agents
        
        Args:
            global_reward: Total reward from environment
            action_contributions: How much each agent contributed
            
        Returns:
            agent_rewards: Reward for each agent
        """
        # Simple credit assignment based on action influence
        content_weight = action_contributions.get('content_weight', 0.5)
        assessment_weight = action_contributions.get('assessment_weight', 0.5)
        
        agent_rewards = {
            'content': global_reward * content_weight,
            'assessment': global_reward * assessment_weight
        }
        
        return agent_rewards
    
    def save(self, filepath_prefix):
        """Save all models"""
        # Save individual agents
        self.content_agent.agent.save(f"{filepath_prefix}_content.pt")
        self.assessment_agent.agent.save(f"{filepath_prefix}_assessment.pt")
        
        # Save communication network
        torch.save({
            'comm_network': self.comm_network.state_dict(),
            'meta_controller': self.meta_controller.state_dict()
        }, f"{filepath_prefix}_coordination.pt")
        
        print(f"Multi-agent system saved with prefix: {filepath_prefix}")
    
    def load(self, filepath_prefix):
        """Load all models"""
        # Load individual agents
        self.content_agent.agent.load(f"{filepath_prefix}_content.pt")
        self.assessment_agent.agent.load(f"{filepath_prefix}_assessment.pt")
        
        # Load coordination networks
        checkpoint = torch.load(f"{filepath_prefix}_coordination.pt")
        self.comm_network.load_state_dict(checkpoint['comm_network'])
        self.meta_controller.load_state_dict(checkpoint['meta_controller'])
        
        print(f"Multi-agent system loaded from: {filepath_prefix}")
    
    def set_training(self, mode=True):
        """Set training mode for all components"""
        self.training = mode
        self.comm_network.train(mode)
        self.meta_controller.train(mode)