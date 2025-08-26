# Self-play with Variational problem Synthesis (SVS) Framework

Implementation of the Self-play with Variational problem Synthesis (SVS) training strategy for RLVR training.

## About

This framework addresses the entropy collapse problem in Reinforcement Learning with Verifiable Rewards (RLVR) by using self-generated variational problems to maintain policy diversity and improve Pass@k performance.

## Core Implementation

- **Algorithm 1**: Complete SVS training loop as described in the paper
- **GRPO**: Group Relative Policy Optimization with clipping and KL penalty
- **Variational Problem Synthesis**: Generate diverse problems from correct solutions
- **Reward Shaping**: Difficulty-based filtering for synthetic problems
- **Entropy Tracking**: Policy entropy monitoring throughout training

## Quick Start

```python
from svs_framework import SVSConfig, train_svs_model

# Configure training
config = SVSConfig(
    model_name="qwen2.5-7b-instruct",
    total_steps=600,
    batch_size=256,
    group_size=8
)

# Train with SVS
trainer = train_svs_model(config, "path/to/math_problems.jsonl")
```

## Command Line Usage

```bash
python examples/train_svs.py \
    --train_data math_problems.jsonl \
    --model_name "qwen2.5-7b-instruct" \
    --total_steps 600 \
    --batch_size 256
```

## Project Structure

```
svs_framework/
├── core.py              # Data structures and utilities
├── grpo.py              # Group Relative Policy Optimization
├── synthesis.py         # Variational problem synthesis
├── problem_solver.py    # Problem solving and filtering
├── svs_trainer.py       # Main training loop (Algorithm 1)
└── __init__.py          # Package exports
```

## Data Format

Training data should be in JSONL format:
```json
{"problem": "What is 2 + 2?", "answer": "4"}
{"problem": "Solve for x: 3x + 7 = 22", "answer": "5"}
```

## Citation

This implementation is based on the paper:

```bibtex
@article{liang2025svs,
  title={Beyond Pass@1: Self-play with Variational Problem Synthesis Sustains RLVR},
  author={Liang, Xiao and Li, Zhongzhi and Gong, Yeyun and Shen, Yelong and Wu, Ying Nian and Guo, Zhijiang and Chen, Weizhu},
  journal={arXiv preprint arXiv:2508.14029v2},
  year={2025}
}
```

Original paper: https://arxiv.org/abs/2508.14029v2