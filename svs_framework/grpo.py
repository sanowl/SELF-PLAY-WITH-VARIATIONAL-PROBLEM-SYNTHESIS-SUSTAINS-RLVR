"""
Group Relative Policy Optimization (GRPO) implementation for SVS.

This module implements the GRPO algorithm as described in the SVS paper,
which is used as the underlying RLVR optimization strategy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import logging

from .core import TrainingExample, SVSConfig, compute_advantages, Solution, PolicyModel

logger = logging.getLogger(__name__)


class GRPOTrainer(PolicyModel):
    """Group Relative Policy Optimization trainer for SVS."""
    
    def __init__(self, config: SVSConfig):
        super().__init__(config.model_name, config.device)
        self.config = config
        self.device = torch.device(config.device)
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.float16 if "cuda" in config.device else torch.float32,
            device_map="auto" if "cuda" in config.device else None
        )
        
        # Reference model (frozen copy for KL divergence)
        self.reference_model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.float16 if "cuda" in config.device else torch.float32,
            device_map="auto" if "cuda" in config.device else None
        )
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False
            
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=0.01
        )
        
        # Add padding token if needed
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
    def compute_log_probs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, 
                         labels: torch.Tensor, model: nn.Module) -> torch.Tensor:
        """Compute log probabilities for given sequences."""
        with torch.no_grad() if model == self.reference_model else torch.enable_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Shift logits and labels for causal LM
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Compute log probabilities
            log_probs = F.log_softmax(shift_logits, dim=-1)
            gathered_log_probs = log_probs.gather(
                dim=-1, 
                index=shift_labels.unsqueeze(-1)
            ).squeeze(-1)
            
            # Mask out padding tokens
            shift_attention_mask = attention_mask[..., 1:].contiguous()
            masked_log_probs = gathered_log_probs * shift_attention_mask
            
            # Sum log probabilities for each sequence
            sequence_log_probs = masked_log_probs.sum(dim=-1)
            
        return sequence_log_probs
    
    def compute_grpo_loss(self, batch: List[TrainingExample]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute GRPO loss for a batch of training examples."""
        # Tokenize inputs
        prompts = [ex.prompt for ex in batch]
        responses = [ex.response for ex in batch]
        rewards = torch.tensor([ex.reward for ex in batch], device=self.device)
        old_log_probs = torch.tensor([ex.log_prob for ex in batch], device=self.device)
        
        # Tokenize prompt-response pairs
        full_texts = [p + r for p, r in zip(prompts, responses)]
        prompt_texts = prompts
        
        # Encode full sequences
        full_encodings = self.tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt"
        ).to(self.device)
        
        # Encode prompts to find response start positions
        prompt_encodings = self.tokenizer(
            prompt_texts,
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt"
        )
        
        # Create labels (only compute loss on response tokens)
        labels = full_encodings.input_ids.clone()
        for i, prompt_len in enumerate(prompt_encodings.attention_mask.sum(dim=1)):
            labels[i, :prompt_len] = -100  # Ignore prompt tokens in loss
            
        # Compute current log probabilities
        current_log_probs = self.compute_log_probs(
            full_encodings.input_ids,
            full_encodings.attention_mask,
            labels,
            self.model
        )
        
        # Compute reference log probabilities for KL penalty
        reference_log_probs = self.compute_log_probs(
            full_encodings.input_ids,
            full_encodings.attention_mask,
            labels,
            self.reference_model
        )
        
        # Group examples and compute advantages
        groups = self._group_examples(batch)
        all_advantages = []
        
        for group_indices in groups:
            group_rewards = rewards[group_indices]
            advantages = compute_advantages(group_rewards.cpu().tolist())
            all_advantages.extend(advantages)
            
        advantages = torch.tensor(all_advantages, device=self.device)
        
        # Compute probability ratios
        log_ratios = current_log_probs - old_log_probs
        ratios = torch.exp(log_ratios)
        
        # Clipped surrogate objective
        clip_epsilon = self.config.clip_epsilon
        clipped_ratios = torch.clamp(ratios, 1 - clip_epsilon, 1 + clip_epsilon)
        
        policy_loss_1 = ratios * advantages
        policy_loss_2 = clipped_ratios * advantages
        policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
        
        # KL penalty
        kl_penalty = (current_log_probs - reference_log_probs).mean()
        
        # Total loss
        total_loss = policy_loss + self.config.beta_kl * kl_penalty
        
        # Metrics
        metrics = {
            'policy_loss': policy_loss.item(),
            'kl_penalty': kl_penalty.item(),
            'total_loss': total_loss.item(),
            'mean_advantage': advantages.mean().item(),
            'mean_ratio': ratios.mean().item(),
        }
        
        return total_loss, metrics
    
    def _group_examples(self, batch: List[TrainingExample]) -> List[List[int]]:
        """Group examples by problem for advantage computation."""
        group_size = self.config.group_size
        groups = []
        
        for i in range(0, len(batch), group_size):
            end_idx = min(i + group_size, len(batch))
            groups.append(list(range(i, end_idx)))
            
        return groups
    
    def train_step(self, batch: List[TrainingExample]) -> Dict[str, float]:
        """Perform one training step."""
        self.model.train()
        self.optimizer.zero_grad()
        
        loss, metrics = self.compute_grpo_loss(batch)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return metrics
    
    def generate_solutions(self, problems: List[str], num_solutions: int = 8,
                         temperature: float = 1.0, max_tokens: int = 2048) -> List[List[Solution]]:
        """Generate multiple solutions for given problems."""
        self.model.eval()
        
        all_solutions = []
        
        with torch.no_grad():
            for problem in problems:
                # Format prompt
                prompt = f"Solve the following problem step by step:\n\n{problem}\n\nSolution:"
                
                solutions = []
                for _ in range(num_solutions):
                    inputs = self.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=1024
                    ).to(self.device)
                    
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        return_dict_in_generate=True,
                        output_scores=True
                    )
                    
                    # Decode response (exclude prompt)
                    response = self.tokenizer.decode(
                        outputs.sequences[0][inputs.input_ids.shape[1]:],
                        skip_special_tokens=True
                    ).strip()
                    
                    # Calculate log probability for this generation
                    log_prob = self.compute_log_prob_for_generation(prompt, response)
                    
                    # Calculate entropy from logits
                    entropy = 0.0
                    if hasattr(outputs, 'scores') and outputs.scores:
                        # Calculate entropy from the last token's logits
                        last_logits = outputs.scores[-1][0]  # Last token, first batch
                        probs = F.softmax(last_logits, dim=-1)
                        log_probs = F.log_softmax(last_logits, dim=-1)
                        entropy = -(probs * log_probs).sum().item()
                    
                    # Extract answer
                    from .core import RewardVerifier
                    verifier = RewardVerifier()
                    extracted_answer = verifier.extract_answer(response)
                    
                    # Tokenize for tokens
                    tokens = self.tokenizer.encode(response, add_special_tokens=False)
                    
                    solution = Solution(
                        text=response,
                        extracted_answer=extracted_answer,
                        log_prob=log_prob,
                        entropy=entropy,
                        tokens=tokens
                    )
                    
                    solutions.append(solution)
                    
                all_solutions.append(solutions)
                
        return all_solutions
    
    def compute_log_prob_for_generation(self, prompt: str, response: str) -> float:
        """Compute log probability for a prompt-response pair."""
        self.model.eval()
        
        full_text = prompt + response
        
        inputs = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        prompt_inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )
        
        # Create labels (only compute on response tokens)
        labels = inputs.input_ids.clone()
        prompt_len = prompt_inputs.attention_mask.sum()
        labels[0, :prompt_len] = -100
        
        with torch.no_grad():
            log_prob = self.compute_log_probs(
                inputs.input_ids,
                inputs.attention_mask,
                labels,
                self.model
            )
            
        return log_prob.item()
    
    def get_policy_entropy(self, prompts: List[str]) -> float:
        """Calculate the entropy of the policy on given prompts."""
        self.model.eval()
        
        total_entropy = 0.0
        count = 0
        
        with torch.no_grad():
            for prompt in prompts:
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1024
                ).to(self.device)
                
                outputs = self.model(**inputs)
                logits = outputs.logits[0, -1, :]  # Last token logits
                
                # Compute entropy
                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                entropy = -(probs * log_probs).sum()
                
                total_entropy += entropy.item()
                count += 1
                
        return total_entropy / count if count > 0 else 0.0
    
    def save_model(self, path: str):
        """Save the current model."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        
    def load_model(self, path: str):
        """Load a saved model."""
        self.model = AutoModelForCausalLM.from_pretrained(path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
    
    def synthesize_problems(self, solutions: List[str], num_problems: int = 8) -> List[str]:
        """Synthesize variational problems from correct solutions."""
        self.model.eval()
        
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

        synthetic_problems = []
        
        with torch.no_grad():
            for solution in solutions:
                problems_for_solution = []
                
                for _ in range(num_problems):
                    prompt = SYNTHESIS_PROMPT_TEMPLATE.format(solution=solution)
                    
                    inputs = self.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=1024
                    ).to(self.device)
                    
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=512,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
                    
                    # Decode response (exclude prompt)
                    response = self.tokenizer.decode(
                        outputs[0][inputs.input_ids.shape[1]:],
                        skip_special_tokens=True
                    ).strip()
                    
                    # Extract problem from response
                    problem_text = self._extract_problem_from_synthesis_response(response)
                    
                    if problem_text:
                        problems_for_solution.append(problem_text)
                
                synthetic_problems.extend(problems_for_solution)
                
        return synthetic_problems
    
    def _extract_problem_from_synthesis_response(self, response: str) -> str:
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
            
        return ""
    
    def calculate_log_probs(self, prompts: List[str], responses: List[str]) -> List[float]:
        """Calculate log probabilities for prompt-response pairs."""
        log_probs = []
        
        for prompt, response in zip(prompts, responses):
            log_prob = self.compute_log_prob_for_generation(prompt, response)
            log_probs.append(log_prob)
            
        return log_probs