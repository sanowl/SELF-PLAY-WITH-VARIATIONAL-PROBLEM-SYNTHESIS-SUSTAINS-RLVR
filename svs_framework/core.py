"""
Core data structures and utilities for the Self-play with Variational problem Synthesis (SVS) framework.

This module implements the data structures needed for SVS training as described in:
"BEYOND PASS@1: SELF-PLAY WITH VARIATIONAL PROBLEM SYNTHESIS SUSTAINS RLVR"
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Union, Tuple
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical
import numpy as np
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class ProblemType(Enum):
    """Enum for different types of problems in the training pipeline."""
    ORIGINAL = "original"
    SYNTHETIC = "synthetic"


@dataclass
class Solution:
    """Represents a generated solution to a problem."""
    text: str
    extracted_answer: str
    log_prob: float
    entropy: float
    tokens: List[int]
    

@dataclass
class Problem:
    """Represents a mathematical problem with its metadata."""
    text: str
    ground_truth_answer: str
    problem_type: ProblemType
    source_problem_id: Optional[str] = None
    difficulty_score: Optional[float] = None
    

@dataclass
class ProblemSolutionPair:
    """Represents a problem-solution pair with associated metadata."""
    problem: Problem
    solutions: List[Solution]
    rewards: List[float]
    accuracy: float
    group_size: int
    

@dataclass
class TrainingExample:
    """Represents a training example for RLVR."""
    prompt: str
    response: str
    reward: float
    log_prob: float
    advantages: List[float]
    problem_type: ProblemType
    

class ExperienceBuffer:
    """Buffer to store training experiences for SVS."""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.experiences: List[TrainingExample] = []
        
    def add(self, experience: TrainingExample):
        """Add an experience to the buffer."""
        self.experiences.append(experience)
        if len(self.experiences) > self.max_size:
            self.experiences.pop(0)
            
    def add_batch(self, experiences: List[TrainingExample]):
        """Add a batch of experiences to the buffer."""
        for exp in experiences:
            self.add(exp)
            
    def sample(self, batch_size: int) -> List[TrainingExample]:
        """Sample a batch of experiences from the buffer."""
        if len(self.experiences) < batch_size:
            return self.experiences.copy()
        
        indices = np.random.choice(len(self.experiences), batch_size, replace=False)
        return [self.experiences[i] for i in indices]
    
    def clear(self):
        """Clear all experiences from the buffer."""
        self.experiences.clear()
        
    def __len__(self):
        return len(self.experiences)


class PolicyModel:
    """Abstract base class for policy models used in SVS."""
    
    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        
    def generate_solutions(
        self, 
        problems: List[str], 
        num_solutions: int = 8,
        temperature: float = 1.0,
        max_tokens: int = 2048
    ) -> List[List[Solution]]:
        """Generate multiple solutions for given problems."""
        raise NotImplementedError("Subclasses must implement generate_solutions")
        
    def synthesize_problems(
        self, 
        solutions: List[str], 
        num_problems: int = 8
    ) -> List[str]:
        """Synthesize variational problems from correct solutions."""
        raise NotImplementedError("Subclasses must implement synthesize_problems")
        
    def calculate_log_probs(self, prompts: List[str], responses: List[str]) -> List[float]:
        """Calculate log probabilities for prompt-response pairs."""
        raise NotImplementedError("Subclasses must implement calculate_log_probs")
        
    def get_policy_entropy(self, prompts: List[str]) -> float:
        """Calculate the entropy of the policy on given prompts."""
        raise NotImplementedError("Subclasses must implement get_policy_entropy")


class RewardVerifier:
    """Base class for reward verification."""
    
    def __init__(self):
        pass
        
    def extract_answer(self, solution_text: str) -> str:
        """Extract the final answer from a solution."""
        # Simple extraction - look for boxed answer or last number
        import re
        
        # Look for boxed answer
        boxed_match = re.search(r'\\boxed\{([^}]+)\}', solution_text)
        if boxed_match:
            return boxed_match.group(1).strip()
            
        # Look for "The answer is X"
        answer_match = re.search(r'[Tt]he answer is\s*([^\.\n]+)', solution_text)
        if answer_match:
            return answer_match.group(1).strip()
            
        # Look for numbers at the end
        number_match = re.search(r'(\d+(?:\.\d+)?)\s*$', solution_text.strip())
        if number_match:
            return number_match.group(1)
            
        # Return empty if no answer found
        return ""
        
    def verify_answer(self, solution_text: str, ground_truth: str) -> bool:
        """Verify if the solution matches the ground truth."""
        extracted = self.extract_answer(solution_text)
        return self._normalize_answer(extracted) == self._normalize_answer(ground_truth)
        
    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer for comparison."""
        # Remove whitespace and convert to lowercase
        normalized = answer.strip().lower()
        
        # Handle fractions
        if '/' in normalized:
            try:
                parts = normalized.split('/')
                if len(parts) == 2:
                    num, den = float(parts[0]), float(parts[1])
                    normalized = str(num / den)
            except:
                pass
                
        return normalized
        
    def calculate_accuracy(self, solutions: List[str], ground_truth: str) -> float:
        """Calculate accuracy for a group of solutions."""
        correct = sum(1 for sol in solutions if self.verify_answer(sol, ground_truth))
        return correct / len(solutions) if solutions else 0.0


@dataclass
class SVSConfig:
    """Configuration for SVS training."""
    # Model settings
    model_name: str = "qwen2.5-7b-instruct"
    device: str = "cuda"
    
    # Training parameters
    learning_rate: float = 1e-6
    batch_size: int = 256
    group_size: int = 8
    num_variational_problems: int = 8
    total_steps: int = 600
    
    # SVS specific parameters
    acc_low: float = 0.125  # 12.5%
    acc_high: float = 0.5   # 50%
    synthetic_acc_low: float = 0.125  # 12.5%
    synthetic_acc_high: float = 0.625  # 62.5%
    
    # GRPO parameters
    clip_epsilon: float = 0.2
    beta_kl: float = 0.01
    
    # Logging and evaluation
    log_every: int = 10
    eval_every: int = 50
    save_every: int = 100
    
    # Data paths
    train_data_path: str = "data/math_12k.jsonl"
    eval_data_path: str = "data/aime_24.jsonl"
    output_dir: str = "outputs/svs_training"


def compute_advantages(rewards: List[float]) -> List[float]:
    """Compute group-relative advantages as in GRPO."""
    if len(rewards) <= 1:
        return [0.0] * len(rewards)
        
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    if std_reward == 0:
        return [0.0] * len(rewards)
        
    advantages = [(r - mean_reward) / std_reward for r in rewards]
    return advantages


def calculate_entropy(logits: torch.Tensor) -> float:
    """Calculate entropy from logits."""
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(-1).mean()
    return entropy.item()


class MetricsTracker:
    """Track training metrics for SVS."""
    
    def __init__(self):
        self.metrics = {
            'step': [],
            'train_loss': [],
            'policy_entropy': [],
            'pass_at_1': [],
            'pass_at_k': [],
            'original_problem_acc': [],
            'synthetic_problem_acc': [],
            'total_problems': [],
            'synthetic_problems': []
        }
        
    def log_metrics(self, step: int, **kwargs):
        """Log metrics for a training step."""
        self.metrics['step'].append(step)
        
        for key, value in kwargs.items():
            if key in self.metrics:
                self.metrics[key].append(value)
            else:
                logger.warning(f"Unknown metric: {key}")
                
    def get_latest_metrics(self) -> Dict[str, Any]:
        """Get the latest metrics."""
        if not self.metrics['step']:
            return {}
            
        latest = {}
        for key, values in self.metrics.items():
            if values:
                latest[key] = values[-1]
                
        return latest
        
    def save_metrics(self, filepath: str):
        """Save metrics to a file."""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)
            
    def load_metrics(self, filepath: str):
        """Load metrics from a file."""
        import json
        with open(filepath, 'r') as f:
            self.metrics = json.load(f)