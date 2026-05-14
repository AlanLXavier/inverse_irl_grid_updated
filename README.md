# Inverse Reinforcement Learning for Gridworld

A comprehensive framework for **Inverse Reinforcement Learning (IRL)** in gridworld environments. Given expert demonstrations, IRL infers the underlying reward function the expert is optimizing. This project implements multiple classic IRL algorithms, preference-based reward learning with the Bradley-Terry model, and **active preference learning** for improved query efficiency.

## Features

- **Custom Gridworld Environment** — configurable grid size, obstacles, terminal states, stochastic transitions, and collision penalties
- **Three Classic IRL Algorithms:**
  - Linear Programming IRL (Ng & Russell, 2000)
  - Maximum Margin IRL (Abbeel & Ng, 2004)
  - Maximum Entropy IRL (Ziebart et al., 2008)
- **Preference-Based Reward Learning** — Bradley-Terry model for learning rewards from pairwise trajectory comparisons
- **Active Preference Learning** — uncertainty sampling to select the most informative trajectory pairs, reducing the number of queries needed
- **RL Policy Training** — value iteration, policy iteration, and Q-learning with recovered rewards
- **Rich Visualization** — reward heatmaps, policy arrows, trajectory paths, learning curves, and reward comparisons
- **Interactive Dashboard** — Streamlit app for exploring IRL and active learning with real-time 2D/3D visualizations
- **Experiment Runner** — automated comparison of all algorithms with comprehensive metrics

## Project Structure

```
inverse_rl_gridworld/
├── environment/
│   └── gridworld_env.py          # Gridworld environment with stochastic dynamics
├── data/
│   └── trajectory_generator.py   # Expert and random trajectory generation
├── irl_algorithms/
│   ├── linear_programming_irl.py # LP-based IRL (Ng & Russell, 2000)
│   ├── max_margin_irl.py         # Max-margin IRL (Abbeel & Ng, 2004)
│   └── max_entropy_irl.py        # Maximum entropy IRL (Ziebart et al., 2008)
├── preference/
│   └── bradley_terry.py          # Bradley-Terry model with active query selection
├── policy/
│   └── rl_training.py            # Value iteration, policy iteration, Q-learning
├── utils/
│   └── helpers.py                # Metrics, normalization, serialization utilities
├── visualization/
│   └── reward_visualizer.py      # Plotting: heatmaps, trajectories, comparisons
├── experiments/
│   └── run_experiments.py        # Automated experiment orchestration
├── main.py                       # CLI entry point
├── app.py                        # Streamlit interactive dashboard
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/AlanLXavier/inverse_rl_gridworld.git
cd inverse_rl_gridworld/inverse_rl_gridworld
pip install -r requirements.txt
```

## Quick Start

### Command-Line Demos

```bash
# Explore the gridworld environment
python main.py --demo environment

# Generate and visualize expert trajectories
python main.py --demo trajectory

# Compare active vs. random preference learning (Bradley-Terry)
python main.py --demo bradley-terry

# Train an RL policy from a recovered reward
python main.py --demo rl-training

# Run a specific IRL algorithm
python main.py --algorithm LPIRL
python main.py --algorithm MMIRL
python main.py --algorithm MaxEntIRL

# Run the full experiment suite
python main.py --experiment full

# Run all component tests
python main.py --test all
```

### Interactive Dashboard

```bash
streamlit run app.py
```

The dashboard provides interactive controls for grid size, obstacles, query budget, and batch size, with real-time 2D/3D reward visualization and policy animation.

## Algorithms

### Linear Programming IRL (LPIRL)

Formulates IRL as a constrained optimization: find a reward vector that makes the expert policy optimal under Bellman constraints while favoring sparse solutions. Supports both `cvxpy` and `pulp` solvers.

### Maximum Margin IRL (MMIRL)

Iteratively finds a reward function that maximizes the margin between the expert's feature expectations and those of any other policy. Uses quadratic programming to find separating hyperplanes.

### Maximum Entropy IRL (MaxEntIRL)

Learns reward weights by maximizing the likelihood of expert trajectories under the principle of maximum entropy — the least-committed distribution over behavior consistent with observed feature expectations.

### Bradley-Terry Preference Model

Learns a reward function from pairwise comparisons of trajectories: $P(\tau_A \succ \tau_B) = \sigma(R(\tau_A) - R(\tau_B))$, where $R(\tau) = w^T\phi(\tau)$. The model is fit via gradient ascent on log-likelihood with L2 regularization.

### Active Preference Learning

Instead of randomly selecting trajectory pairs for comparison, the active learner selects pairs where the current model is most uncertain (i.e., where $P(\tau_A \succ \tau_B) \approx 0.5$). This maximizes information gain per query, significantly reducing the number of human comparisons needed.

## Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `grid_size` | Grid dimensions (rows, cols) | `(5, 5)` |
| `noise` | Transition stochasticity | `0.1` |
| `discount` | Discount factor $\gamma$ | `0.9` |
| `R_max` | Maximum reward magnitude | `1.0` |
| `n_expert_trajectories` | Number of expert demos | `10`–`30` |
| `learning_rate` | Gradient descent step size | `0.1` |
| `regularization` | L2 regularization strength | `0.01` |
| `n_queries_total` | Total preference queries | `200` |
| `batch_size` | Queries per training round | `40` |
| `n_candidates` | Candidate pool for active selection | `200` |

## Evaluation Metrics

- **Reward metrics:** Pearson correlation, MSE, MAE, RMSE, $R^2$, cosine similarity, SNR
- **Policy metrics:** mean reward, success rate, trajectory length
- **Learning efficiency:** correlation vs. number of queries (active vs. random)

## Dependencies

- Python 3.8+
- `numpy`, `matplotlib`, `seaborn`
- `cvxpy` or `pulp` (LP/QP solvers)
- `streamlit`, `plotly` (dashboard)
- `tqdm`, `pyyaml`

See [requirements.txt](inverse_rl_gridworld/requirements.txt) for the full list.

## License

MIT
