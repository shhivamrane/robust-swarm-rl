# robust-swarm-rl

**Does l_inf robustness protect drone swarms from realistic GPS spoofing? A threat-model mismatch study.**

Work in progress (started 29 Nov 2026). A small PPO drone swarm in gym-pybullet-drones is hardened with standard l_inf defences (noise augmentation, PGD adversarial training, SA-PPO-style regularisation) and then evaluated against physically realistic, rate-limited GPS-spoofing ramps and a Byzantine neighbour, with a detector to measure how stealthy each attack is.

- Research background and threat parameters: [RESEARCH.md](RESEARCH.md)
- Milestones and progress: [PLAN.md](PLAN.md)

Setup, results and reproduction instructions will be added as milestones complete.
