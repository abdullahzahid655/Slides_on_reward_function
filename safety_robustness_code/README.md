# 🤖 Safe, Robust & Explainable RL Agent

<p align="center">
  <img src="https://img.shields.io/badge/Phase-5%20%2B%206-brightgreen?style=for-the-badge" alt="Phase 5 & 6">
  <img src="https://img.shields.io/badge/Reinforcement-Learning-blue?style=for-the-badge" alt="RL">
  <img src="https://img.shields.io/badge/Safe%20AI-purple?style=for-the-badge" alt="Safe AI">
  <img src="https://img.shields.io/badge/PyTorch-red?style=for-the-badge" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License">
</p>

### Phase 5 + Phase 6 of the Reinforcement Learning Roadmap Series

**Author:** Abdullah Zahid  
**LinkedIn:** [linkedin.com/in/abdullahzahid655](https://linkedin.com/in/abdullahzahid655)  
**GitHub:** [github.com/abdullahzahid655](https://github.com/abdullahzahid655)

---

## 📌 Project Overview

This notebook is the companion project for **Phase 5 (Offline RL)** and **Phase 6 (Safety, Robustness & Explainability)** of the LinkedIn RL Roadmap series.

We build **one unified RL agent** on `CartPole-v1` (extended with a safety cost signal) and layer on four advanced techniques:

| Component | Phase | Technique | Purpose |
|:---------|:-----:|:---------|:---------|
| Baseline Agent | 1–4 | Standard DQN | Foundation |
| Offline Pre-training | Phase 5 | Behaviour Cloning | Learn from data, no env interaction |
| Safety Constraints | Phase 6 | PPO-Lagrangian (CMDP) | Stay within safety budget |
| Robustness | Phase 6 | SA-DQN + FGSM Training | Resist adversarial/noisy observations |
| Explainability | Phase 6 | SHAP + Policy Distillation | Interpretable, auditable decisions |

---

## 🌍 Environment: Safe CartPole

We extend `gymnasium`'s `CartPole-v1` into a **Constrained MDP (CMDP)**:

| Metric | Value |
|:-------|:------|
| **Reward** | +1 per timestep (maximize survival) |
| **Safety Cost** | +1 when `|pole_angle| > 0.15 rad` |
| **Safety Budget** | b = 20 cost units per episode |
| **Goal** | Maximize reward **while keeping total cost ≤ b** |

```
Objective: max J^r   s.t.   J^c ≤ b
```

---

## 🧠 Technical Architecture

### Neural Network Designs

```
python
# Dual Q-Network: Separate heads for reward and cost
class DualQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU()
        )
        self.reward_head = nn.Linear(128, action_dim)
        self.cost_head = nn.Linear(128, action_dim)
```

### Key Algorithms

| Algorithm | Purpose |
|:---------|:---------|
| **Behaviour Cloning** | Offline pre-training from heuristic data |
| **PPO-Lagrangian** | Safety-constrained policy optimization |
| **SA-DQN** | State-Adversarial DQN for robustness |
| **FGSM** | Fast Gradient Sign Method for adversarial training |
| **SHAP** | Model-agnostic feature importance |
| **Policy Distillation** | DNN → Decision Tree conversion |

---

## 📊 Results Summary

| Agent | Avg Reward (last 50 ep) | Avg Cost (last 50 ep) | Budget Respected? |
|:-----|:----------------------|:---------------------|:-----------------:|
| Baseline DQN + BC | High | Often > 20 | ❌ |
| Safe DQN (Lagrangian) | Moderate-High | ≤ 20 | ✅ |
| Robust DQN (SA-DQN) | High (under noise) | Moderate | ✅ (under noise) |

### Robustness Stress Test

| Noise Level (σ) | Baseline DQN | Robust DQN |
|:---------------|:-------------|:-----------|
| 0.0 | Peak | Peak |
| 0.1 | Degraded | Near-peak |
| 0.2 | Collapsed | Moderate |

---

## ⚙️ Installation

### Option 1 — Run Cell 1 (Automatic)

The notebook automatically creates a virtual environment and installs all dependencies:

```
bash
# Just open the notebook and run Cell 1
jupyter notebook safety_robust_RL_examples.ipynb
```

### Option 2 — Manual Install

```
bash
git clone https://github.com/abdullahzahid655/rl-roadmap-phase5-6-safety.git
cd rl-roadmap-phase5-6-safety
pip install numpy==1.24.3 scipy==1.10.1 torch gymnasium matplotlib seaborn scikit-learn pandas tqdm shap==0.42.1
jupyter notebook safety_robust_RL_examples.ipynb
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|:--------|:--------|:---------|
| `torch` | Latest | Neural networks & FGSM |
| `gymnasium` | Latest | CartPole-v1 environment |
| `numpy` | 1.24.3 | Numerical operations |
| `shap` | 0.42.1 | Explainability |
| `scikit-learn` | Latest | Decision tree distillation |
| `matplotlib` / `seaborn` | Latest | Visualizations |

---

## 🗂️ File Structure

```
rl-roadmap-phase5-6-safety/
│
├── safety_robust_RL_examples.ipynb   # Main notebook
├── README.md                         # This file
├── outputs/
│   ├── comparison_dashboard.png      # 4-panel agent comparison
│   ├── shap_feature_importance.png   # SHAP bar charts
│   ├── policy_tree.png               # Distilled decision tree
│   └── robustness_eval.png           # Noise stress test curves
```

---

## 🔬 What's Inside (Notebook Sections)

| Section | Content |
|:--------|:--------|
| 1 | Environment Setup — Virtual env, packages, kernel |
| 2 | Safe CartPole Environment — Cost tracking, noise injection |
| 3 | Neural Networks — QNetwork, DualQNetwork, ReplayBuffer |
| 4 | Phase 5: Offline Pre-training — Behaviour Cloning |
| 5 | Phase 6: Safe RL — Lagrangian CMDP training |
| 6 | Phase 6: Robust RL — SA-DQN + FGSM |
| 7 | Training — Side-by-side agent comparison |
| 8 | SHAP Explainability — Feature importance analysis |
| 9 | Policy Distillation — DNN → Decision Tree |
| 10 | Comparison Dashboard — 4-panel visualization |
| 11 | Robustness Stress Test — Noise evaluation |
| 12 | Summary & Key Takeaways |

---

## 🔗 RL Roadmap Series

This is part of an ongoing LinkedIn series covering the complete RL curriculum:

| Phase | Topic | Status |
|:-----|:-----|:------:|
| Phase 1–4 | Foundations, DQN, Policy Gradient, Actor-Critic | ✅ |
| **Phase 5** | **Offline RL & Imitation Learning** | **✅** |
| **Phase 6** | **Safety, Robustness & Explainability** | **✅** |
| Phase 7 | Model-Based RL & World Models | 🔜 |

Follow on LinkedIn to stay updated: [linkedin.com/in/abdullahzahid655](https://linkedin.com/in/abdullahzahid655)

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## ⭐ Acknowledgments

- [Gymnasium](https://gymnasium.farama.org/) for the CartPole environment
- [SHAP](https://github.com/slundberg/shap) for model explainability
- The RL research community for PPO-Lagrangian and SA-DQN methods

---

## 👏 Support

If this project helped you, please:

- ⭐ **Star the repository** — it helps others find it
- 🔄 **Repost** — share with your network
- 💬 **Comment** — let me know your thoughts

---

<p align="center">
  <sub>Built with 🔥 and Reinforcement Learning</sub>
</p>
