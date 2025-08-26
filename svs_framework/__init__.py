"""
Self-play with Variational problem Synthesis (SVS) Framework

Implementation of the SVS training strategy from:
"BEYOND PASS@1: SELF-PLAY WITH VARIATIONAL PROBLEM SYNTHESIS SUSTAINS RLVR"

This framework provides:
- GRPO (Group Relative Policy Optimization) training
- Variational problem synthesis from correct solutions  
- Complete SVS training pipeline
- Entropy tracking and Pass@k evaluation
"""

from .core import (
    Problem, Solution, ProblemSolutionPair, TrainingExample,
    ExperienceBuffer, SVSConfig, MetricsTracker, ProblemType,
    RewardVerifier, compute_advantages, calculate_entropy
)

from .grpo import GRPOTrainer
from .synthesis import VariationalProblemSynthesizer, create_synthesis_pipeline
from .problem_solver import ProblemSolver, SVSProblemPipeline
from .svs_trainer import SVSTrainer, train_svs_model

__version__ = "1.0.0"
__author__ = "Claude Code Implementation"

__all__ = [
    # Core classes
    "Problem",
    "Solution", 
    "ProblemSolutionPair",
    "TrainingExample",
    "ExperienceBuffer",
    "SVSConfig",
    "MetricsTracker",
    "ProblemType",
    "RewardVerifier",
    
    # Training components
    "GRPOTrainer",
    "VariationalProblemSynthesizer",
    "ProblemSolver",
    "SVSProblemPipeline",
    "SVSTrainer",
    
    # Utilities
    "compute_advantages",
    "calculate_entropy",
    "create_synthesis_pipeline",
    "train_svs_model",
]