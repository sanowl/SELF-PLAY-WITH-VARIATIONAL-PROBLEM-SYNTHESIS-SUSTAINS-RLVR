"""
Problem solving and filtering logic for SVS training.

This module implements the problem solving pipeline, including filtering
challenging problems and managing the training data buffer.
"""

from typing import List, Dict, Any, Tuple, Optional
import logging
import numpy as np
from collections import defaultdict

from .core import (
    Problem, Solution, ProblemSolutionPair, TrainingExample, 
    ProblemType, RewardVerifier, compute_advantages
)

logger = logging.getLogger(__name__)


class ProblemSolver:
    """Handles problem solving and filtering for SVS training."""
    
    def __init__(self, model_interface, verifier: Optional[RewardVerifier] = None):
        """
        Initialize the problem solver.
        
        Args:
            model_interface: Interface to the language model
            verifier: Reward verifier for checking solutions
        """
        self.model_interface = model_interface
        self.verifier = verifier or RewardVerifier()
        
    def solve_problems(
        self, 
        problems: List[Problem], 
        group_size: int = 8
    ) -> List[ProblemSolutionPair]:
        """
        Solve a batch of problems with multiple solution attempts.
        
        Args:
            problems: List of problems to solve
            group_size: Number of solutions to generate per problem
            
        Returns:
            List of problem-solution pairs with metadata
        """
        problem_texts = [p.text for p in problems]
        
        # Generate solutions for all problems
        all_solutions = self.model_interface.generate_solutions(
            problem_texts, 
            num_solutions=group_size
        )
        
        problem_solution_pairs = []
        
        for problem, solution_objects in zip(problems, all_solutions):
            # Solution objects already created by model interface
            solutions = solution_objects
            rewards = []
            
            for solution in solutions:
                # Verify correctness using extracted answer
                is_correct = self.verifier.verify_answer(
                    solution.text, 
                    problem.ground_truth_answer
                )
                
                reward = 1.0 if is_correct else 0.0
                rewards.append(reward)
                
            # Calculate group accuracy
            accuracy = sum(rewards) / len(rewards) if rewards else 0.0
            
            pair = ProblemSolutionPair(
                problem=problem,
                solutions=solutions,
                rewards=rewards,
                accuracy=accuracy,
                group_size=group_size
            )
            
            problem_solution_pairs.append(pair)
            
        return problem_solution_pairs
    
    def filter_challenging_problems(
        self, 
        problem_pairs: List[ProblemSolutionPair],
        acc_low: float = 0.125,
        acc_high: float = 0.5
    ) -> List[ProblemSolutionPair]:
        """
        Filter problems that are challenging (moderate accuracy).
        
        Args:
            problem_pairs: List of problem-solution pairs
            acc_low: Minimum accuracy threshold
            acc_high: Maximum accuracy threshold
            
        Returns:
            Filtered list of challenging problems
        """
        challenging = []
        
        for pair in problem_pairs:
            if acc_low <= pair.accuracy <= acc_high:
                challenging.append(pair)
                logger.debug(f"Problem marked as challenging (acc={pair.accuracy:.3f}): {pair.problem.text[:50]}...")
            else:
                logger.debug(f"Problem filtered out (acc={pair.accuracy:.3f}): {pair.problem.text[:50]}...")
                
        logger.info(f"Filtered {len(challenging)}/{len(problem_pairs)} problems as challenging")
        return challenging
    
    def filter_training_problems(
        self, 
        problem_pairs: List[ProblemSolutionPair]
    ) -> List[ProblemSolutionPair]:
        """
        Filter problems suitable for training (mixed correct/incorrect solutions).
        
        Args:
            problem_pairs: List of problem-solution pairs
            
        Returns:
            Filtered list suitable for training
        """
        training_pairs = []
        
        for pair in problem_pairs:
            # Only include if there are both correct and incorrect solutions
            correct_count = sum(pair.rewards)
            if 0 < correct_count < pair.group_size:
                training_pairs.append(pair)
                
        logger.info(f"Filtered {len(training_pairs)}/{len(problem_pairs)} problems for training")
        return training_pairs
    
    def extract_correct_solutions(
        self, 
        problem_pairs: List[ProblemSolutionPair]
    ) -> List[Tuple[Problem, Solution]]:
        """
        Extract correct solutions from problem-solution pairs.
        
        Args:
            problem_pairs: List of problem-solution pairs
            
        Returns:
            List of (problem, correct_solution) tuples
        """
        correct_pairs = []
        
        for pair in problem_pairs:
            for solution, reward in zip(pair.solutions, pair.rewards):
                if reward > 0:  # Correct solution
                    correct_pairs.append((pair.problem, solution))
                    
        logger.info(f"Extracted {len(correct_pairs)} correct solutions")
        return correct_pairs
    
    def create_training_examples(
        self, 
        problem_pairs: List[ProblemSolutionPair],
        example_type: str = "problem_solving"
    ) -> List[TrainingExample]:
        """
        Create training examples from problem-solution pairs.
        
        Args:
            problem_pairs: List of problem-solution pairs
            example_type: Type of training example ("problem_solving" or "synthesis")
            
        Returns:
            List of training examples
        """
        training_examples = []
        
        for pair in problem_pairs:
            # Compute advantages for this group
            advantages = compute_advantages(pair.rewards)
            
            # Create training examples
            for solution, reward, advantage in zip(pair.solutions, pair.rewards, advantages):
                if example_type == "problem_solving":
                    prompt = f"Solve the following problem step by step:\n\n{pair.problem.text}\n\nSolution:"
                elif example_type == "synthesis":
                    prompt = solution.text  # For synthesis, the solution is the prompt
                else:
                    raise ValueError(f"Unknown example type: {example_type}")
                
                example = TrainingExample(
                    prompt=prompt,
                    response=solution.text if example_type == "problem_solving" else pair.problem.text,
                    reward=reward,
                    log_prob=solution.log_prob,
                    advantages=[advantage],
                    problem_type=pair.problem.problem_type
                )
                
                training_examples.append(example)
                
        return training_examples


class SVSProblemPipeline:
    """Complete problem processing pipeline for SVS training."""
    
    def __init__(self, model_interface, config):
        """
        Initialize the pipeline.
        
        Args:
            model_interface: Interface to the language model
            config: SVS configuration
        """
        self.model_interface = model_interface
        self.config = config
        self.solver = ProblemSolver(model_interface)
        self.verifier = RewardVerifier()
        
    def process_original_problems(
        self, 
        problems: List[Problem]
    ) -> Tuple[List[TrainingExample], List[Tuple[Problem, Solution]]]:
        """
        Process original problems through the complete pipeline.
        
        Args:
            problems: List of original problems
            
        Returns:
            Tuple of (training_examples, correct_solution_pairs)
        """
        logger.info(f"Processing {len(problems)} original problems...")
        
        # Solve problems
        problem_pairs = self.solver.solve_problems(
            problems, 
            group_size=self.config.group_size
        )
        
        # Filter for training (mixed correct/incorrect)
        training_pairs = self.solver.filter_training_problems(problem_pairs)
        
        # Create training examples
        training_examples = self.solver.create_training_examples(
            training_pairs, 
            example_type="problem_solving"
        )
        
        # Filter challenging problems and extract correct solutions
        challenging_pairs = self.solver.filter_challenging_problems(
            problem_pairs,
            acc_low=self.config.acc_low,
            acc_high=self.config.acc_high
        )
        
        correct_solution_pairs = self.solver.extract_correct_solutions(challenging_pairs)
        
        logger.info(f"Created {len(training_examples)} training examples")
        logger.info(f"Extracted {len(correct_solution_pairs)} correct solutions for synthesis")
        
        return training_examples, correct_solution_pairs
    
    def process_synthetic_problems(
        self, 
        synthetic_problems: List[Problem]
    ) -> List[TrainingExample]:
        """
        Process synthetic problems and create training examples.
        
        Args:
            synthetic_problems: List of synthetic problems
            
        Returns:
            List of training examples
        """
        logger.info(f"Processing {len(synthetic_problems)} synthetic problems...")
        
        # Solve synthetic problems
        problem_pairs = self.solver.solve_problems(
            synthetic_problems,
            group_size=self.config.group_size
        )
        
        # Filter for training
        training_pairs = self.solver.filter_training_problems(problem_pairs)
        
        # Create training examples
        training_examples = self.solver.create_training_examples(
            training_pairs,
            example_type="problem_solving"
        )
        
        logger.info(f"Created {len(training_examples)} training examples from synthetic problems")
        
        return training_examples
    
    def create_synthesis_examples(
        self, 
        correct_solution_pairs: List[Tuple[Problem, Solution]],
        synthetic_problems: List[Problem]
    ) -> List[TrainingExample]:
        """
        Create training examples for the synthesis task.
        
        Args:
            correct_solution_pairs: List of (problem, correct_solution) pairs
            synthetic_problems: List of synthetic problems generated from these solutions
            
        Returns:
            List of training examples for synthesis
        """
        synthesis_examples = []
        
        # Create synthesis training examples
        for (original_problem, solution), synthetic_problem in zip(
            correct_solution_pairs, synthetic_problems
        ):
            # Reward based on whether synthetic problem meets difficulty criteria
            synthetic_pairs = self.solver.solve_problems(
                [synthetic_problem],
                group_size=self.config.group_size
            )
            
            if synthetic_pairs:
                synthetic_accuracy = synthetic_pairs[0].accuracy
                
                # Apply reward shaping as described in the paper
                if (self.config.synthetic_acc_low <= synthetic_accuracy <= 
                    self.config.synthetic_acc_high):
                    reward = 1.0
                else:
                    reward = 0.0
                    
                # Compute log probability for synthesis
                log_prob = self.model_interface.compute_log_prob_for_generation(
                    solution.text,
                    synthetic_problem.text
                )
                
                synthesis_example = TrainingExample(
                    prompt=solution.text,
                    response=synthetic_problem.text,
                    reward=reward,
                    log_prob=log_prob,
                    advantages=[reward],  # Simple advantage based on reward
                    problem_type=ProblemType.SYNTHETIC
                )
                
                synthesis_examples.append(synthesis_example)
                
        logger.info(f"Created {len(synthesis_examples)} synthesis training examples")
        
        return synthesis_examples