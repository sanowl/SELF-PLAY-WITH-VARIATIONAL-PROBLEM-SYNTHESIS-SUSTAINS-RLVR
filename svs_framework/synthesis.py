"""
Variational Problem Synthesis component for SVS.

This module implements the problem synthesis functionality that generates
variational problems from correct solutions to challenging problems.
"""

from typing import List, Dict, Any, Optional, Tuple
import logging
from .core import Problem, Solution, ProblemType, RewardVerifier

logger = logging.getLogger(__name__)


class VariationalProblemSynthesizer:
    """Synthesizes variational problems from correct solutions."""
    
    SYNTHESIS_PROMPT_TEMPLATE = """As an expert in educational assessment and mathematical problem synthesis, carefully examine the following model-generated response:

<response>
{solution}
</response>

The solution is assured to be correct. Your goal is to generate variants for the original problem that would most plausibly elicit such a response. To achieve this, carefully follow these steps:

1. Identify the topic and context indicated by the response.
2. Infer the type of reasoning or calculation involved (e.g., numerical calculation, conceptual explanation, comparison, opinion).
3. Determine the most likely educational purpose or learning objective behind the problem.

Based on your analysis, write a clear, concise, and natural-sounding original problem in English that satisfies the following criteria:
- Precisely aligns with the provided response.
- Reflects a realistic problem that could appear in an educational context or standard curriculum.
- Is explicit, measurable, and unambiguous.

Provide your final synthetic problem formatted strictly as:
```text
[Your synthetic problem here]
```"""
    
    def __init__(self, model_interface):
        """
        Initialize the synthesizer.
        
        Args:
            model_interface: Interface to the language model for synthesis
        """
        self.model_interface = model_interface
        self.verifier = RewardVerifier()
        
    def synthesize_from_solution(
        self, 
        original_problem: Problem,
        correct_solution: Solution, 
        num_variants: int = 8
    ) -> List[Problem]:
        """
        Synthesize variational problems from a correct solution.
        
        Args:
            original_problem: The original problem
            correct_solution: A correct solution to the original problem
            num_variants: Number of variants to generate
            
        Returns:
            List of synthesized variational problems
        """
        synthesis_prompt = self.SYNTHESIS_PROMPT_TEMPLATE.format(
            solution=correct_solution.text
        )
        
        # Generate multiple variants
        variants = []
        for _ in range(num_variants):
            try:
                # Generate variant using the model
                response = self._generate_synthesis_response(synthesis_prompt)
                
                # Extract the problem text from the response
                problem_text = self._extract_problem_from_response(response)
                
                if problem_text:
                    variant = Problem(
                        text=problem_text,
                        ground_truth_answer=original_problem.ground_truth_answer,
                        problem_type=ProblemType.SYNTHETIC,
                        source_problem_id=original_problem.text[:50]  # Use first 50 chars as ID
                    )
                    variants.append(variant)
                    
            except Exception as e:
                logger.warning(f"Failed to synthesize variant: {e}")
                continue
                
        return variants
    
    def _generate_synthesis_response(self, prompt: str) -> str:
        """Generate a synthesis response using the model."""
        return self.model_interface.generate_text(
            prompt=prompt,
            max_tokens=512,
            temperature=0.7,
            stop_sequences=["```"]
        )
    
    def _extract_problem_from_response(self, response: str) -> Optional[str]:
        """Extract the synthesized problem from the model response."""
        import re
        
        # Look for text between ```text and ```
        pattern = r'```text\s*\n?(.*?)\n?```'
        match = re.search(pattern, response, re.DOTALL)
        
        if match:
            return match.group(1).strip()
            
        # Fallback: look for text after "```"
        lines = response.split('\n')
        in_code_block = False
        problem_lines = []
        
        for line in lines:
            if line.strip().startswith('```'):
                if in_code_block:
                    break
                else:
                    in_code_block = True
                    continue
                    
            if in_code_block:
                problem_lines.append(line)
                
        if problem_lines:
            return '\n'.join(problem_lines).strip()
            
        return None
    
    def validate_synthetic_problems(
        self, 
        synthetic_problems: List[Problem],
        model_interface,
        num_test_solutions: int = 4
    ) -> List[Tuple[Problem, float, List[str]]]:
        """
        Validate synthetic problems by testing if the model can solve them.
        
        Args:
            synthetic_problems: List of synthetic problems to validate
            model_interface: Interface to test the problems
            num_test_solutions: Number of test solutions to generate per problem
            
        Returns:
            List of tuples: (problem, accuracy, test_solutions)
        """
        validated_problems = []
        
        for problem in synthetic_problems:
            try:
                # Generate test solutions
                test_solutions = model_interface.generate_solutions(
                    [problem.text], 
                    num_solutions=num_test_solutions
                )[0]
                
                # Calculate accuracy
                accuracy = self.verifier.calculate_accuracy(
                    test_solutions, 
                    problem.ground_truth_answer
                )
                
                validated_problems.append((problem, accuracy, test_solutions))
                
            except Exception as e:
                logger.warning(f"Failed to validate problem: {e}")
                validated_problems.append((problem, 0.0, []))
                
        return validated_problems
    
    def filter_synthetic_problems(
        self,
        validated_problems: List[Tuple[Problem, float, List[str]]],
        acc_low: float = 0.125,
        acc_high: float = 0.625
    ) -> List[Problem]:
        """
        Filter synthetic problems based on accuracy criteria.
        
        Args:
            validated_problems: List of (problem, accuracy, solutions) tuples
            acc_low: Minimum accuracy threshold
            acc_high: Maximum accuracy threshold
            
        Returns:
            List of filtered problems that meet the criteria
        """
        filtered = []
        
        for problem, accuracy, solutions in validated_problems:
            if acc_low <= accuracy <= acc_high:
                filtered.append(problem)
                logger.debug(f"Accepted synthetic problem with accuracy {accuracy:.3f}")
            else:
                logger.debug(f"Rejected synthetic problem with accuracy {accuracy:.3f}")
                
        return filtered
    
    def synthesize_batch(
        self,
        problem_solution_pairs: List[Tuple[Problem, Solution]],
        num_variants_per_problem: int = 8,
        acc_low: float = 0.125,
        acc_high: float = 0.625
    ) -> List[Problem]:
        """
        Synthesize and validate a batch of variational problems.
        
        Args:
            problem_solution_pairs: List of (problem, solution) pairs
            num_variants_per_problem: Number of variants per original problem
            acc_low: Minimum accuracy for validation
            acc_high: Maximum accuracy for validation
            
        Returns:
            List of validated synthetic problems
        """
        all_synthetic_problems = []
        
        logger.info(f"Synthesizing problems from {len(problem_solution_pairs)} solutions...")
        
        # Generate synthetic problems
        for problem, solution in problem_solution_pairs:
            variants = self.synthesize_from_solution(
                problem, 
                solution, 
                num_variants_per_problem
            )
            all_synthetic_problems.extend(variants)
            
        logger.info(f"Generated {len(all_synthetic_problems)} synthetic problems")
        
        # Validate synthetic problems
        if all_synthetic_problems:
            validated = self.validate_synthetic_problems(
                all_synthetic_problems,
                self.model_interface
            )
            
            # Filter based on accuracy
            filtered_problems = self.filter_synthetic_problems(
                validated, acc_low, acc_high
            )
            
            logger.info(f"Validated and filtered to {len(filtered_problems)} problems")
            
            return filtered_problems
            
        return []


class ModelInterface:
    """Interface for interacting with language models for synthesis."""
    
    def __init__(self, model_wrapper):
        """
        Initialize with a model wrapper.
        
        Args:
            model_wrapper: Wrapper around the actual model (e.g., GRPOTrainer)
        """
        self.model_wrapper = model_wrapper
        
    def generate_text(
        self, 
        prompt: str, 
        max_tokens: int = 512, 
        temperature: float = 0.7,
        stop_sequences: Optional[List[str]] = None
    ) -> str:
        """Generate text using the model."""
        # Format the prompt for generation
        inputs = [prompt]
        
        # Generate using the model wrapper
        outputs = self.model_wrapper.generate_solutions(
            inputs, 
            num_solutions=1,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return outputs[0][0] if outputs and outputs[0] else ""
        
    def generate_solutions(
        self, 
        problems: List[str], 
        num_solutions: int = 4
    ) -> List[List[str]]:
        """Generate solutions for problems."""
        solution_objects = self.model_wrapper.generate_solutions(problems, num_solutions)
        # Convert Solution objects to text strings
        return [[sol.text for sol in solutions] for solutions in solution_objects]
    
    def compute_log_prob_for_generation(self, prompt: str, response: str) -> float:
        """Compute log probability for a prompt-response pair."""
        return self.model_wrapper.compute_log_prob_for_generation(prompt, response)


def create_synthesis_pipeline(grpo_trainer) -> VariationalProblemSynthesizer:
    """
    Create a complete synthesis pipeline.
    
    Args:
        grpo_trainer: The GRPO trainer instance
        
    Returns:
        Configured VariationalProblemSynthesizer
    """
    model_interface = ModelInterface(grpo_trainer)
    synthesizer = VariationalProblemSynthesizer(model_interface)
    
    return synthesizer