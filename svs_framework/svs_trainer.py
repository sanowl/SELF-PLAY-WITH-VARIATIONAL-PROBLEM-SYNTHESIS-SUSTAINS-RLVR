"""
Main SVS Training Loop - Implements Algorithm 1 from the paper.

This module implements the complete Self-play with Variational problem Synthesis
training loop as described in Algorithm 1 of the paper.
"""

import os
import json
import logging
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import asdict
import torch

from .core import (
    Problem, Solution, TrainingExample, ExperienceBuffer, 
    SVSConfig, MetricsTracker, ProblemType
)
from .grpo import GRPOTrainer
from .synthesis import create_synthesis_pipeline
from .problem_solver import SVSProblemPipeline

logger = logging.getLogger(__name__)


class SVSTrainer:
    """
    Self-play with Variational problem Synthesis trainer.
    
    Implements Algorithm 1 from the paper:
    "BEYOND PASS@1: SELF-PLAY WITH VARIATIONAL PROBLEM SYNTHESIS SUSTAINS RLVR"
    """
    
    def __init__(self, config: SVSConfig):
        """Initialize the SVS trainer."""
        self.config = config
        self.step = 0
        
        # Initialize components
        self.grpo_trainer = GRPOTrainer(config)
        self.synthesis_pipeline = create_synthesis_pipeline(self.grpo_trainer)
        self.problem_pipeline = SVSProblemPipeline(self.grpo_trainer, config)
        
        # Training buffer and metrics
        self.experience_buffer = ExperienceBuffer()
        self.metrics_tracker = MetricsTracker()
        
        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)
        
        logger.info(f"Initialized SVS trainer with config: {config.model_name}")
        
    def load_training_data(self, data_path: str) -> List[Problem]:
        """Load training data from file."""
        problems = []
        
        with open(data_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                problem = Problem(
                    text=data['problem'],
                    ground_truth_answer=data['answer'],
                    problem_type=ProblemType.ORIGINAL
                )
                problems.append(problem)
                
        logger.info(f"Loaded {len(problems)} problems from {data_path}")
        return problems
    
    def training_step(self, training_data: List[Problem]) -> Dict[str, Any]:
        """
        Execute one training step following Algorithm 1.
        
        This implements lines 4-32 of Algorithm 1 from the paper.
        """
        self.step += 1
        logger.info(f"Starting training step {self.step}")
        
        # Sample batch from training set
        batch_problems = self._sample_batch(training_data, self.config.batch_size)
        
        # Step 1: Original Problem Solving (Algorithm 1, lines 5-11)
        logger.info("Phase 1: Original Problem Solving")
        original_examples, correct_solution_pairs = self.problem_pipeline.process_original_problems(
            batch_problems
        )
        
        # Add original problem solving examples to buffer
        self.experience_buffer.add_batch(original_examples)
        
        # Step 2: Variational Problem Synthesis (Algorithm 1, lines 11-29)
        logger.info("Phase 2: Variational Problem Synthesis")
        synthesis_examples = []
        synthetic_problem_examples = []
        
        if correct_solution_pairs:
            # Synthesize variational problems from correct solutions
            synthetic_problems = self.synthesis_pipeline.synthesize_batch(
                correct_solution_pairs,
                num_variants_per_problem=self.config.num_variational_problems,
                acc_low=self.config.synthetic_acc_low,
                acc_high=self.config.synthetic_acc_high
            )
            
            if synthetic_problems:
                # Step 3: Synthetic Problem Solving (Algorithm 1, lines 15-21)
                logger.info("Phase 3: Synthetic Problem Solving")
                synthetic_problem_examples = self.problem_pipeline.process_synthetic_problems(
                    synthetic_problems
                )
                
                # Create synthesis training examples (Algorithm 1, lines 22-27)
                synthesis_examples = self.problem_pipeline.create_synthesis_examples(
                    correct_solution_pairs,
                    synthetic_problems
                )
        
        # Add all examples to buffer
        self.experience_buffer.add_batch(synthesis_examples)
        self.experience_buffer.add_batch(synthetic_problem_examples)
        
        # Step 4: Policy Update (Algorithm 1, line 31)
        logger.info("Phase 4: Policy Update")
        training_batch = self.experience_buffer.sample(self.config.batch_size)
        
        if training_batch:
            train_metrics = self.grpo_trainer.train_step(training_batch)
        else:
            train_metrics = {}
        
        # Step 5: Clear buffer (Algorithm 1, line 32)
        self.experience_buffer.clear()
        
        # Compute metrics
        step_metrics = self._compute_step_metrics(
            original_examples,
            synthesis_examples, 
            synthetic_problem_examples,
            train_metrics
        )
        
        # Log metrics
        self.metrics_tracker.log_metrics(self.step, **step_metrics)
        
        if self.step % self.config.log_every == 0:
            self._log_step_summary(step_metrics)
            
        return step_metrics
    
    def train(self, training_data: List[Problem]) -> Dict[str, Any]:
        """
        Run the complete SVS training loop.
        
        Implements the full Algorithm 1 from the paper.
        """
        logger.info(f"Starting SVS training for {self.config.total_steps} steps")
        
        for step in range(1, self.config.total_steps + 1):
            # Execute training step
            step_metrics = self.training_step(training_data)
            
            # Periodic evaluation
            if step % self.config.eval_every == 0:
                eval_metrics = self._evaluate()
                step_metrics.update(eval_metrics)
                self.metrics_tracker.log_metrics(self.step, **eval_metrics)
                
            # Periodic saving
            if step % self.config.save_every == 0:
                self._save_checkpoint()
                
        logger.info("Training completed!")
        
        # Final evaluation and save
        final_metrics = self._evaluate()
        self._save_checkpoint()
        self._save_final_results(final_metrics)
        
        return final_metrics
    
    def _sample_batch(self, problems: List[Problem], batch_size: int) -> List[Problem]:
        """Sample a batch of problems for training."""
        import random
        
        if len(problems) <= batch_size:
            return problems.copy()
            
        return random.sample(problems, batch_size)
    
    def _compute_step_metrics(
        self,
        original_examples: List[TrainingExample],
        synthesis_examples: List[TrainingExample],
        synthetic_examples: List[TrainingExample],
        train_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compute metrics for the current step."""
        
        # Count examples by type
        original_count = len(original_examples)
        synthesis_count = len(synthesis_examples)
        synthetic_count = len(synthetic_examples)
        
        # Compute accuracies
        original_acc = np.mean([ex.reward for ex in original_examples]) if original_examples else 0.0
        synthetic_acc = np.mean([ex.reward for ex in synthetic_examples]) if synthetic_examples else 0.0
        
        # Policy entropy (compute on a sample of problems)
        sample_problems = self._get_entropy_sample_problems()
        policy_entropy = self.grpo_trainer.get_policy_entropy(sample_problems)
        
        metrics = {
            'original_problem_count': original_count,
            'synthesis_example_count': synthesis_count,
            'synthetic_problem_count': synthetic_count,
            'total_examples': original_count + synthesis_count + synthetic_count,
            'original_problem_acc': original_acc,
            'synthetic_problem_acc': synthetic_acc,
            'policy_entropy': policy_entropy,
            **train_metrics
        }
        
        return metrics
    
    def _get_entropy_sample_problems(self) -> List[str]:
        """Get a sample of problems for entropy calculation."""
        sample_problems = [
            "What is 2 + 2?",
            "Solve for x: 2x + 5 = 13",
            "Find the area of a circle with radius 3.",
            "What is the derivative of x^2?",
            "Simplify: (x + 1)(x - 1)"
        ]
        return sample_problems
    
    def _evaluate(self) -> Dict[str, Any]:
        """Run evaluation on test set."""
        logger.info("Running evaluation...")
        
        try:
            # Load evaluation data if available
            if os.path.exists(self.config.eval_data_path):
                eval_problems = self.load_training_data(self.config.eval_data_path)
                
                # Evaluate Pass@1 and Pass@k
                pass_at_1 = self._compute_pass_at_k(eval_problems, k=1)
                pass_at_32 = self._compute_pass_at_k(eval_problems, k=32)
                
                eval_metrics = {
                    'eval_pass_at_1': pass_at_1,
                    'eval_pass_at_32': pass_at_32,
                    'eval_problems_count': len(eval_problems)
                }
                
                logger.info(f"Evaluation - Pass@1: {pass_at_1:.3f}, Pass@32: {pass_at_32:.3f}")
                
                return eval_metrics
            else:
                logger.warning(f"Evaluation data not found: {self.config.eval_data_path}")
                return {}
                
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return {}
    
    def _compute_pass_at_k(self, problems: List[Problem], k: int = 1) -> float:
        """Compute Pass@k metric."""
        if not problems:
            return 0.0
            
        successes = 0
        
        for problem in problems:
            # Generate k solutions
            solutions = self.grpo_trainer.generate_solutions(
                [problem.text], 
                num_solutions=k
            )[0]
            
            # Check if any solution is correct
            for solution in solutions:
                if self.problem_pipeline.verifier.verify_answer(
                    solution, problem.ground_truth_answer
                ):
                    successes += 1
                    break
                    
        return successes / len(problems)
    
    def _log_step_summary(self, metrics: Dict[str, Any]):
        """Log a summary of the current step."""
        logger.info(f"Step {self.step} Summary:")
        logger.info(f"  Total Examples: {metrics.get('total_examples', 0)}")
        logger.info(f"  Original Accuracy: {metrics.get('original_problem_acc', 0):.3f}")
        logger.info(f"  Synthetic Accuracy: {metrics.get('synthetic_problem_acc', 0):.3f}")
        logger.info(f"  Policy Entropy: {metrics.get('policy_entropy', 0):.3f}")
        
        if 'total_loss' in metrics:
            logger.info(f"  Training Loss: {metrics['total_loss']:.4f}")
            
    def _save_checkpoint(self):
        """Save model and training state."""
        checkpoint_dir = os.path.join(self.config.output_dir, f"checkpoint_step_{self.step}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save model
        self.grpo_trainer.save_model(checkpoint_dir)
        
        # Save config
        with open(os.path.join(checkpoint_dir, "config.json"), 'w') as f:
            json.dump(asdict(self.config), f, indent=2)
            
        # Save metrics
        self.metrics_tracker.save_metrics(
            os.path.join(checkpoint_dir, "metrics.json")
        )
        
        logger.info(f"Saved checkpoint to {checkpoint_dir}")
    
    def _save_final_results(self, final_metrics: Dict[str, Any]):
        """Save final training results."""
        results_path = os.path.join(self.config.output_dir, "final_results.json")
        
        results = {
            'config': asdict(self.config),
            'final_metrics': final_metrics,
            'training_steps': self.step,
            'all_metrics': self.metrics_tracker.metrics
        }
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        logger.info(f"Saved final results to {results_path}")


def train_svs_model(config: SVSConfig, train_data_path: str) -> SVSTrainer:
    """
    Main training function for SVS.
    
    Args:
        config: SVS training configuration
        train_data_path: Path to training data
        
    Returns:
        Trained SVS model
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create trainer
    trainer = SVSTrainer(config)
    
    # Load training data
    training_data = trainer.load_training_data(train_data_path)
    
    # Run training
    trainer.train(training_data)
    
    return trainer


# Import numpy for metrics computation
import numpy as np