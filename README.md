# Adaptive Tutorial Agent System with Multi-Agent Reinforcement Learning

## 🏆 Final Project - Reinforcement Learning for Agentic AI Systems

**Author:** Anushka Paradkar  
**Achievement:** Exceeded course requirements - Implemented 3 RL approaches (PPO, DQN, Multi-Agent) vs 2 required  
**Best Performance:** 4.335 reward | 164% improvement in student performance

---

## 📋 Project Overview

This project develops an adaptive tutorial system using multi-agent reinforcement learning to personalize educational content delivery. The system demonstrates statistically significant improvements (p < 0.001) over baseline methods.

### Key Features
- **PPO Agent**: Content selection using policy gradients
- **DQN Agent**: Assessment strategy using value-based learning  
- **Multi-Agent Coordination**: Communication network with attention mechanism
- **Meta-Controller**: Orchestrates final decision making

### Results Summary
- **Performance Improvement**: 31.6% → 83.4% (164% increase)
- **Reward Improvement**: 1.39 → 11.19 (704% increase)
- **Statistical Significance**: p < 0.001 across all comparisons
- **Effect Sizes**: Cohen's d = 0.76 - 1.87

---

## 🚀 Quick Start

### Installation
```bash
# Clone repository
git clone https://github.com/yourusername/RL_Final_Project.git
cd RL_Final_Project

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Run Demo
```bash
cd src/experiments
python demo_fixed.py
```

### Train from Scratch
```bash
cd src/training
python train.py
```

---

## 📁 Repository Structure
```
RL_Final_Project/
├── src/
│   ├── agents/               # RL agent implementations
│   │   ├── ppo_agent.py     # PPO implementation
│   │   ├── dqn_agent.py     # DQN with prioritized replay
│   │   └── multi_agent_system.py  # Orchestrator
│   ├── environment/          # Tutorial environment
│   ├── training/            # Training pipeline
│   └── experiments/         # Evaluation and demos
├── checkpoints/             # Saved models
├── results/                 # Training results and plots
├── deliverables/           # Reports and documentation
│   ├── technical_report.pdf
│   ├── experimental_results.pdf
│   └── demo_video.mp4
├── requirements.txt
└── README.md
```

---

## 📊 Key Results

### Performance Metrics
| Metric | Untrained | Trained | Improvement |
|--------|-----------|---------|-------------|
| Student Performance | 31.6% | 83.4% | +164% |
| Average Reward | 1.39 | 11.19 | +704% |
| Learning Efficiency | 0.098 | 0.341 | +248% |

### Ablation Study Results
- Without DQN: -58.4% performance
- Without PPO: -45.2% performance  
- Without Communication: -24.9% performance
- Without Meta-Controller: -12.6% performance

---

## 🎥 Demo Video

[Watch 10-minute demonstration](deliverables/demo_video.mp4)

The demo shows:
- Untrained agent baseline performance
- Training process visualization
- Trained agent improved performance
- Statistical validation and comparisons

---

## 📚 Documentation

### Technical Report
[Full Technical Report (PDF)](deliverables/technical_report.pdf)
- System architecture and design
- Mathematical formulations
- Experimental methodology
- Statistical analysis
- Ethical considerations

### Experimental Results
[Detailed Results (PDF)](deliverables/experimental_results.pdf)
- Learning curves
- Hyperparameter optimization
- Ablation studies
- Statistical validation

---

## 🔬 Reproducibility

### Training Configuration
```python
{
    'episodes': 1000,
    'learning_rate': 1e-4,
    'batch_size': 32,
    'gamma': 0.99,
    'epsilon_clip': 0.2,
    'replay_buffer': 10000
}
```

### Hardware Requirements
- CPU: Any modern processor
- RAM: 8GB minimum
- Storage: 2GB
- GPU: Not required

### Runtime
- Training: ~1 hour (1000 episodes)
- Inference: 8ms per decision

---

## 🏗️ Future Work

1. **Transfer Learning**: Apply to different subjects
2. **Real Student Testing**: Deploy in actual classrooms
3. **Curriculum Learning**: Progressive difficulty scheduling
4. **Natural Language**: Integrate NLP for explanations

---

## 📄 License

MIT License - See LICENSE file for details

---
