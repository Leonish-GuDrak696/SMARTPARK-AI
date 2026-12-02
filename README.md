# SMARTPARK-AI

**Adaptive Multi-Agent Reinforcement Learning for Collision-Aware Smart Parking with Dynamic Reward Optimization**

SMARTPARK-AI is a SUMO-based smart parking research prototype that explores how multiple autonomous vehicles can coordinate parking decisions in a shared, dynamic road-network environment using reinforcement learning.

**Project theme:** Multi-Agent Car Parking using Reinforcement Learning.

## 1. Problem Statement

Autonomous vehicles often face difficulties in finding suitable parking spaces, performing safe parking manoeuvres, and coordinating with other vehicles in crowded parking environments. Traditional rule-based parking systems have limited adaptability to dynamic obstacles and changing traffic conditions.

SMARTPARK-AI explores a multi-agent reinforcement learning approach in which multiple vehicles interact within a shared simulated environment and learn parking allocation strategies while considering safety, congestion, travel distance, and parking completion.

## 2. Project Overview

The project combines:

- SUMO-based road-network and traffic simulation.
- Multiple autonomous vehicles operating in a shared environment.
- Reinforcement learning using Proximal Policy Optimization (PPO).
- Parking allocation across multiple parking areas.
- Action masking to prevent infeasible parking selections.
- Collision-aware environment logic and traffic coordination.
- Dynamic reward components for parking completion, safety, congestion, elapsed time, and distance.
- Scenario generation for grid, organic, and radial road layouts.
- Training, checkpoint management, evaluation, and visualization tools.

### Reinforcement Learning Architecture

The current implementation uses a **shared PPO policy** to make parking allocation decisions for multiple vehicles.

The policy selects from four actions:

1. Select parking area 1.
2. Select parking area 2.
3. Select parking area 3.
4. Wait.

Infeasible parking choices are restricted through action masking. The current policy uses a 23-dimensional observation space.

SUMO handles vehicle movement, routes, road networks, and junction behaviour. The PPO policy makes parking allocation decisions; it does not directly control every vehicle's movement through every junction.

The multi-agent aspect comes from multiple vehicles interacting within the same environment. This implementation should not be confused with fully decentralized independent-agent learning or a completed MAPPO implementation.

## 3. Technology Stack

- **Python** — core implementation and orchestration.
- **PyTorch** — reinforcement learning model.
- **SUMO** — road traffic and vehicle simulation.
- **Pygame CE** — graphical simulation.
- **NumPy** — numerical operations.
- **NetworkX** — network and graph operations.
- **Shapely** — geometric operations.
- **Matplotlib and Pandas** — training and evaluation analysis.
- **Pytest** — automated testing.

SUMO is an external application and must be installed separately for SUMO-backed workflows. Python packages alone do not install the SUMO simulator.

## 4. Repository Structure

```text
SMARTPARK-AI/
├── agents/                 # PPO policy and action management
├── data/
│   └── scenarios/
│       ├── generated/      # Generated city scenarios
│       └── sumo/           # SUMO network files
├── environment/            # Parking, traffic, movement and safety logic
├── models/
│   └── checkpoints/        # Trained model checkpoint
├── orchestration/          # Simulation orchestration
├── results/
│   └── graphs/             # Evaluation data and analysis figures
├── rewards/                # Reward components
├── tests/                  # Automated tests
├── tools/                  # Network and scenario audit utilities
├── training/               # Training, rollout and evaluation
├── visualization/          # Simulation and visualization tools
├── config.py
├── main.py
├── pytest.ini
├── requirements.txt
└── requirements-dev.txt