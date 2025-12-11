"""
Tutorial Environment for Reinforcement Learning
This simulates student learning behavior and responses
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple
import json
import random

@dataclass
class StudentProfile:
    """Student profile with learning characteristics"""
    student_id: int
    knowledge_level: float  # 0-1, current knowledge
    learning_speed: float   # How fast they learn
    attention_span: float   # Minutes they can focus
    preferred_difficulty: float  # 0-1, their comfort level
    historical_performance: List[float]
    topic_mastery: Dict[str, float]
    learning_style: str  # 'visual', 'auditory', 'kinesthetic'

class TutorialEnvironment:
    """
    Simulated educational environment for training RL agents
    """
    def __init__(self, num_students=100, num_topics=10, num_contents=20):
        self.num_students = num_students
        self.num_topics = num_topics
        self.num_contents = num_contents
        
        # Generate diverse student profiles
        self.students = self.generate_student_profiles()
        
        # Current episode state
        self.current_student = None
        self.current_student_idx = 0
        self.session_length = 0
        self.session_performance = []
        self.max_session_length = 60  # minutes
        
        # Content library
        self.content_library = self.create_content_library()
        
        # Tracking metrics
        self.episode_count = 0
        self.total_rewards = []
        
    def generate_student_profiles(self):
        """Generate diverse student profiles for training"""
        profiles = []
        learning_styles = ['visual', 'auditory', 'kinesthetic']
        
        for i in range(self.num_students):
            # Use beta distribution for more realistic distributions
            profile = StudentProfile(
                student_id=i,
                knowledge_level=np.random.beta(2, 5),  # Most students start with low knowledge
                learning_speed=np.random.gamma(2, 0.5),  # Varied learning speeds
                attention_span=max(10, np.random.normal(30, 10)),  # 30±10 minutes average
                preferred_difficulty=np.random.beta(3, 3),  # Bell curve around medium difficulty
                historical_performance=[],
                topic_mastery={f"topic_{j}": np.random.beta(2, 5) 
                              for j in range(self.num_topics)},
                learning_style=random.choice(learning_styles)
            )
            profiles.append(profile)
        return profiles
    
    def create_content_library(self):
        """Create a library of educational content"""
        content_library = {}
        content_types = ['video', 'text', 'interactive', 'quiz', 'example']
        
        for i in range(self.num_contents):
            content_library[i] = {
                'content_id': i,
                'topic': f"topic_{i % self.num_topics}",
                'difficulty': np.random.beta(3, 3),  # 0-1 difficulty scale
                'duration': np.random.randint(5, 30),  # 5-30 minutes
                'type': random.choice(content_types),
                'effectiveness': {  # How effective for each learning style
                    'visual': np.random.uniform(0.5, 1.0),
                    'auditory': np.random.uniform(0.5, 1.0),
                    'kinesthetic': np.random.uniform(0.5, 1.0)
                }
            }
        return content_library
    
    def reset(self):
        """Reset environment for new episode"""
        # Select a random student
        self.current_student_idx = np.random.randint(0, self.num_students)
        self.current_student = self.students[self.current_student_idx]
        
        # Reset session variables
        self.session_length = 0
        self.session_performance = []
        self.episode_count += 1
        
        # Return initial state
        return self.get_state()
    
    def get_state(self):
        """
        Get current state representation
        Returns a numpy array with all relevant features
        """
        student = self.current_student
        
        # Student features (6 dimensions)
        student_features = np.array([
            student.knowledge_level,
            student.learning_speed,
            min(student.attention_span / 60.0, 1.0),  # Normalize to 0-1
            student.preferred_difficulty,
            len(student.historical_performance) / 100.0 if len(student.historical_performance) < 100 else 1.0,
            np.mean(student.historical_performance[-10:]) if student.historical_performance else 0.5
        ])
        
        # Topic mastery (10 dimensions for 10 topics)
        topic_mastery = np.array(list(student.topic_mastery.values()))
        
        # Session features (4 dimensions)
        session_features = np.array([
            min(self.session_length / 60.0, 1.0),  # Normalized session length
            np.mean(self.session_performance[-5:]) if self.session_performance else 0.5,
            np.std(self.session_performance[-5:]) if len(self.session_performance) > 1 else 0.0,
            1.0 if student.learning_style == 'visual' else (0.5 if student.learning_style == 'auditory' else 0.0)
        ])
        
        # Combine all features (total: 20 dimensions)
        state = np.concatenate([student_features, topic_mastery, session_features])
        
        return state.astype(np.float32)
    
    def step(self, action):
        """
        Execute action and return (next_state, reward, done, info)
        
        Action is a dictionary with:
        - content_id: which content to show (0-19)
        - difficulty_adjustment: how to adjust difficulty (-1 to 1)
        - assessment_type: type of assessment (0-4)
        """
        # Parse action
        if isinstance(action, dict):
            content_id = action.get('content_id', 0)
            difficulty_adj = action.get('difficulty_adjustment', 0)
            assessment_type = action.get('assessment_type', 0)
        else:
            # Simple action space: just content selection
            content_id = action
            difficulty_adj = 0
            assessment_type = 0
        
        # Get content details
        content = self.content_library.get(content_id % self.num_contents)
        
        # Simulate student learning
        performance = self.simulate_learning(content, difficulty_adj)
        
        # Calculate rewards
        immediate_reward = self.calculate_immediate_reward(performance)
        learning_gain = self.calculate_learning_gain(performance, content)
        engagement_bonus = self.calculate_engagement_bonus(performance)
        
        # Total reward (weighted combination)
        reward = 0.5 * immediate_reward + 0.3 * learning_gain + 0.2 * engagement_bonus
        
        # Update student state
        self.update_student_state(performance, content)
        
        # Update session state
        self.session_length += content['duration']
        self.session_performance.append(performance['score'])
        
        # Check if episode is done
        done = self.check_done(performance)
        
        # Get next state
        next_state = self.get_state()
        
        # Compile info dictionary
        info = {
            'performance': performance,
            'immediate_reward': immediate_reward,
            'learning_gain': learning_gain,
            'engagement_bonus': engagement_bonus,
            'content': content,
            'student_id': self.current_student_idx,
            'session_length': self.session_length
        }
        
        return next_state, reward, done, info
    
    def simulate_learning(self, content, difficulty_adj):
        """Simulate how well the student learns from the content"""
        student = self.current_student
        
        # Adjust content difficulty
        adjusted_difficulty = np.clip(content['difficulty'] + difficulty_adj, 0, 1)
        
        # Calculate difficulty match (students learn best at appropriate difficulty)
        difficulty_match = 1.0 - abs(adjusted_difficulty - student.preferred_difficulty)
        difficulty_match = max(0.3, difficulty_match)  # Minimum 30% effectiveness
        
        # Learning style match
        style_match = content['effectiveness'][student.learning_style]
        
        # Attention factor (decreases over time)
        attention_factor = max(0.3, student.attention_span / 60.0)
        
        # Calculate base performance
        base_performance = (
            student.knowledge_level * 0.3 +  # Prior knowledge helps
            student.learning_speed * 0.3 +    # Learning speed matters
            difficulty_match * 0.2 +          # Right difficulty is important
            style_match * 0.2                 # Learning style match
        )
        
        # Apply attention factor
        actual_performance = base_performance * attention_factor
        
        # Add some randomness (student mood, external factors)
        noise = np.random.normal(0, 0.05)
        final_score = np.clip(actual_performance + noise, 0, 1)
        
        # Simulate time spent (affected by engagement)
        time_spent = content['duration'] * (0.8 + 0.4 * final_score)
        
        # Simulate if student completes the content
        completion_threshold = 0.4  # Need at least 40% performance to complete
        completed = final_score >= completion_threshold
        
        # Update attention span
        attention_decay = np.random.uniform(1, 3) if final_score < 0.5 else np.random.uniform(0, 1)
        student.attention_span = max(0, student.attention_span - attention_decay)
        
        return {
            'score': final_score,
            'time_spent': time_spent,
            'completed': completed,
            'difficulty_match': difficulty_match,
            'style_match': style_match,
            'attention_level': attention_factor
        }
    
    def calculate_immediate_reward(self, performance):
        """Calculate immediate reward based on performance"""
        score = performance['score']
        completed = performance['completed']
        
        # Base reward from score
        reward = score
        
        # Bonus for completion
        if completed:
            reward += 0.2
        
        # Penalty for very poor performance (might indicate wrong content choice)
        if score < 0.3:
            reward -= 0.1
        
        return np.clip(reward, -1, 1)
    
    def calculate_learning_gain(self, performance, content):
        """Calculate learning gain (improvement in knowledge)"""
        student = self.current_student
        topic = content['topic']
        
        # Current mastery
        current_mastery = student.topic_mastery[topic]
        
        # Potential gain (more room to improve = more potential gain)
        potential_gain = 1.0 - current_mastery
        
        # Actual gain based on performance
        actual_gain = potential_gain * performance['score'] * 0.1  # 10% max gain per content
        
        # Update mastery
        student.topic_mastery[topic] = min(1.0, current_mastery + actual_gain)
        
        return actual_gain
    
    def calculate_engagement_bonus(self, performance):
        """Calculate bonus for maintaining student engagement"""
        # High attention level is good
        attention_bonus = performance['attention_level'] * 0.3
        
        # Good difficulty match keeps students engaged
        difficulty_bonus = performance['difficulty_match'] * 0.3
        
        # Learning style match improves engagement
        style_bonus = performance['style_match'] * 0.4
        
        return attention_bonus + difficulty_bonus + style_bonus
    
    def update_student_state(self, performance, content):
        """Update student profile based on learning outcome"""
        student = self.current_student
        
        # Add to performance history
        student.historical_performance.append(performance['score'])
        
        # Update overall knowledge level (moving average)
        recent_performance = student.historical_performance[-10:]
        student.knowledge_level = 0.7 * student.knowledge_level + 0.3 * np.mean(recent_performance)
        
        # Learning speed adapts slightly based on success
        if performance['score'] > 0.7:
            student.learning_speed = min(1.0, student.learning_speed * 1.01)
        elif performance['score'] < 0.3:
            student.learning_speed = max(0.1, student.learning_speed * 0.99)
    
    def check_done(self, performance):
        """Check if the learning session should end"""
        # End conditions:
        # 1. Session too long
        if self.session_length >= self.max_session_length:
            return True
        
        # 2. Student attention depleted
        if self.current_student.attention_span <= 0:
            return True
        
        # 3. Student consistently failing (3 consecutive scores < 0.3)
        if len(self.session_performance) >= 3:
            if all(score < 0.3 for score in self.session_performance[-3:]):
                return True
        
        # 4. Student mastered all topics (average mastery > 0.9)
        avg_mastery = np.mean(list(self.current_student.topic_mastery.values()))
        if avg_mastery > 0.9:
            return True
        
        return False
    
    def get_student_summary(self):
        """Get summary statistics for current student"""
        if not self.current_student:
            return None
        
        student = self.current_student
        return {
            'student_id': student.student_id,
            'final_knowledge': student.knowledge_level,
            'average_performance': np.mean(student.historical_performance) if student.historical_performance else 0,
            'topics_mastered': sum(1 for mastery in student.topic_mastery.values() if mastery > 0.7),
            'total_topics': len(student.topic_mastery),
            'session_length': self.session_length,
            'learning_style': student.learning_style
        }