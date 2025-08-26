#!/usr/bin/env python3
"""
Example script to train a model using SVS (Self-play with Variational problem Synthesis).

This script demonstrates how to use the SVS framework to train a language model
on mathematical reasoning tasks, following the methodology from:
"BEYOND PASS@1: SELF-PLAY WITH VARIATIONAL PROBLEM SYNTHESIS SUSTAINS RLVR"
"""

import argparse
import logging
import json
from pathlib import Path

from svs_framework import SVSConfig, train_svs_model


def main():
    parser = argparse.ArgumentParser(
        description="Train a model using SVS framework"
    )
    
    # Model and data arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="microsoft/DialoGPT-medium",  # Use a smaller model for demo
        help="Hugging Face model name"
    )
    parser.add_argument(
        "--train_data",
        type=str,
        required=True,
        help="Path to training data (JSONL format)"
    )
    parser.add_argument(
        "--eval_data", 
        type=str,
        help="Path to evaluation data (JSONL format)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./svs_output",
        help="Output directory for checkpoints and results"
    )
    
    # Training hyperparameters
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-6,
        help="Learning rate for training"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,  # Smaller batch size for demo
        help="Training batch size"
    )
    parser.add_argument(
        "--total_steps",
        type=int, 
        default=100,  # Fewer steps for demo
        help="Total training steps"
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=4,  # Smaller group size for demo
        help="Number of solutions generated per problem"
    )
    
    # SVS specific parameters
    parser.add_argument(
        "--acc_low",
        type=float,
        default=0.125,
        help="Lower bound for challenging problem accuracy"
    )
    parser.add_argument(
        "--acc_high", 
        type=float,
        default=0.5,
        help="Upper bound for challenging problem accuracy"
    )
    parser.add_argument(
        "--synthetic_acc_low",
        type=float,
        default=0.125,
        help="Lower bound for synthetic problem validation accuracy"
    )
    parser.add_argument(
        "--synthetic_acc_high",
        type=float,
        default=0.625,
        help="Upper bound for synthetic problem validation accuracy"
    )
    
    # Logging and evaluation
    parser.add_argument(
        "--log_every",
        type=int,
        default=5,
        help="Log metrics every N steps"
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=20,
        help="Run evaluation every N steps"
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=50,
        help="Save checkpoint every N steps"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for training"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(Path(args.output_dir) / "training.log"),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting SVS training...")
    logger.info(f"Arguments: {vars(args)}")
    
    # Create SVS configuration
    config = SVSConfig(
        # Model settings
        model_name=args.model_name,
        device=args.device,
        
        # Training parameters
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        group_size=args.group_size,
        num_variational_problems=args.group_size,
        total_steps=args.total_steps,
        
        # SVS parameters
        acc_low=args.acc_low,
        acc_high=args.acc_high,
        synthetic_acc_low=args.synthetic_acc_low,
        synthetic_acc_high=args.synthetic_acc_high,
        
        # Paths
        train_data_path=args.train_data,
        eval_data_path=args.eval_data or "",
        output_dir=args.output_dir,
        
        # Logging
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every
    )
    
    # Validate input files
    if not Path(args.train_data).exists():
        raise FileNotFoundError(f"Training data not found: {args.train_data}")
        
    if args.eval_data and not Path(args.eval_data).exists():
        logger.warning(f"Evaluation data not found: {args.eval_data}")
        
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    with open(Path(args.output_dir) / "config.json", 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    try:
        # Train the model
        trainer = train_svs_model(config, args.train_data)
        
        logger.info("Training completed successfully!")
        logger.info(f"Results saved to: {args.output_dir}")
        
        # Print final metrics
        final_metrics = trainer.metrics_tracker.get_latest_metrics()
        logger.info("Final Metrics:")
        for key, value in final_metrics.items():
            logger.info(f"  {key}: {value}")
            
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


def create_sample_data(output_file: str):
    """Create sample training data for demonstration."""
    sample_problems = [
        {
            "problem": "What is 15 + 27?",
            "answer": "42"
        },
        {
            "problem": "Solve for x: 3x + 7 = 22",
            "answer": "5"
        },
        {
            "problem": "What is the area of a rectangle with length 8 and width 5?",
            "answer": "40"
        },
        {
            "problem": "Find the value of 2^4",
            "answer": "16"
        },
        {
            "problem": "What is 100 - 37?",
            "answer": "63"
        },
        {
            "problem": "Calculate: 6 × 7",
            "answer": "42"
        },
        {
            "problem": "What is the perimeter of a square with side length 4?",
            "answer": "16"
        },
        {
            "problem": "Solve: x/3 = 8",
            "answer": "24"
        },
        {
            "problem": "What is 5! (5 factorial)?",
            "answer": "120"
        },
        {
            "problem": "Find the square root of 64",
            "answer": "8"
        }
    ]
    
    with open(output_file, 'w') as f:
        for problem in sample_problems:
            f.write(json.dumps(problem) + '\n')
            
    print(f"Created sample data with {len(sample_problems)} problems: {output_file}")


if __name__ == "__main__":
    import torch
    
    # If no arguments provided, create sample data and show usage
    import sys
    if len(sys.argv) == 1:
        print("SVS Training Script")
        print("===================")
        print()
        print("This script trains a model using the Self-play with Variational")
        print("problem Synthesis (SVS) framework.")
        print()
        print("Usage:")
        print("  python train_svs.py --train_data <path> [options]")
        print()
        print("To create sample data:")
        print("  python -c \"from train_svs import create_sample_data; create_sample_data('sample_train.jsonl')\"")
        print()
        print("Example:")
        print("  python train_svs.py --train_data sample_train.jsonl --total_steps 50")
        print()
        print("For full options, run:")
        print("  python train_svs.py --help")
    else:
        main()