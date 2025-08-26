#!/usr/bin/env python3
"""
Create sample training and evaluation data for SVS training.
"""

import json
import argparse
from pathlib import Path


def create_math_problems():
    """Create a diverse set of mathematical problems for training."""
    return [
        # Basic arithmetic
        {"problem": "What is 15 + 27?", "answer": "42"},
        {"problem": "Calculate 8 × 7", "answer": "56"},
        {"problem": "What is 144 ÷ 12?", "answer": "12"},
        {"problem": "Find 25 - 13", "answer": "12"},
        {"problem": "What is 2³ (2 to the power of 3)?", "answer": "8"},
        
        # Algebra
        {"problem": "Solve for x: 3x + 7 = 22", "answer": "5"},
        {"problem": "Solve for y: 2y - 5 = 15", "answer": "10"},
        {"problem": "Find x when 4x = 32", "answer": "8"},
        {"problem": "Solve: x/3 = 8", "answer": "24"},
        {"problem": "If 5x + 10 = 35, what is x?", "answer": "5"},
        
        # Geometry
        {"problem": "What is the area of a rectangle with length 8 and width 5?", "answer": "40"},
        {"problem": "Find the perimeter of a square with side length 4", "answer": "16"},
        {"problem": "What is the area of a triangle with base 6 and height 8?", "answer": "24"},
        {"problem": "Calculate the circumference of a circle with radius 3 (use π = 3.14)", "answer": "18.84"},
        {"problem": "What is the area of a circle with radius 2 (use π = 3.14)?", "answer": "12.56"},
        
        # Advanced arithmetic
        {"problem": "What is 5! (5 factorial)?", "answer": "120"},
        {"problem": "Find the square root of 64", "answer": "8"},
        {"problem": "What is 15% of 200?", "answer": "30"},
        {"problem": "Convert 3/4 to a decimal", "answer": "0.75"},
        {"problem": "What is 2.5 × 4.8?", "answer": "12"},
        
        # Word problems
        {"problem": "Sarah has 24 apples. She gives away 8 and buys 12 more. How many apples does she have?", "answer": "28"},
        {"problem": "A train travels 60 miles in 1 hour. How far does it travel in 3 hours?", "answer": "180"},
        {"problem": "Tom scored 85, 92, and 78 on three tests. What is his average score?", "answer": "85"},
        {"problem": "A book costs $12. If you buy 5 books, how much do you pay?", "answer": "60"},
        {"problem": "There are 30 students in a class. If 2/5 of them are girls, how many girls are there?", "answer": "12"},
        
        # Number theory
        {"problem": "Is 17 a prime number?", "answer": "yes"},
        {"problem": "What are the factors of 12?", "answer": "1, 2, 3, 4, 6, 12"},
        {"problem": "What is the GCD of 24 and 36?", "answer": "12"},
        {"problem": "What is the LCM of 4 and 6?", "answer": "12"},
        {"problem": "What is the next prime number after 11?", "answer": "13"},
        
        # Fractions
        {"problem": "Simplify 6/8", "answer": "3/4"},
        {"problem": "What is 1/2 + 1/4?", "answer": "3/4"},
        {"problem": "Calculate 2/3 × 3/4", "answer": "1/2"},
        {"problem": "What is 5/6 - 1/3?", "answer": "1/2"},
        {"problem": "Convert 7/2 to a mixed number", "answer": "3 1/2"},
        
        # Patterns and sequences
        {"problem": "What is the next number in the sequence: 2, 4, 6, 8, ?", "answer": "10"},
        {"problem": "Find the pattern: 1, 4, 9, 16, ?", "answer": "25"},
        {"problem": "What comes next: 3, 6, 12, 24, ?", "answer": "48"},
        {"problem": "Complete the sequence: 100, 90, 80, 70, ?", "answer": "60"},
        {"problem": "What is the 5th term in the sequence 2, 5, 8, 11, ...?", "answer": "14"},
    ]


def create_evaluation_problems():
    """Create problems for evaluation (slightly harder)."""
    return [
        {"problem": "Solve the quadratic equation: x² - 5x + 6 = 0", "answer": "x = 2 or x = 3"},
        {"problem": "What is the derivative of x³ + 2x²?", "answer": "3x² + 4x"},
        {"problem": "Find the integral of 2x + 3", "answer": "x² + 3x + C"},
        {"problem": "What is log₂(16)?", "answer": "4"},
        {"problem": "Solve the system: x + y = 5, 2x - y = 1", "answer": "x = 2, y = 3"},
        {"problem": "What is sin(30°)?", "answer": "1/2"},
        {"problem": "Find the slope of the line through points (1, 2) and (3, 8)", "answer": "3"},
        {"problem": "What is the volume of a sphere with radius 3?", "answer": "36π"},
        {"problem": "Simplify: (x² - 4) ÷ (x - 2)", "answer": "x + 2"},
        {"problem": "What is the sum of the first 10 positive integers?", "answer": "55"},
    ]


def save_problems(problems, filename):
    """Save problems to a JSONL file."""
    with open(filename, 'w') as f:
        for problem in problems:
            f.write(json.dumps(problem) + '\n')


def main():
    parser = argparse.ArgumentParser(description="Create sample data for SVS training")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data",
        help="Directory to save the data files"
    )
    parser.add_argument(
        "--train_size",
        type=int,
        default=None,
        help="Number of training problems to create (default: all)"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create problems
    train_problems = create_math_problems()
    eval_problems = create_evaluation_problems()
    
    # Limit training size if specified
    if args.train_size:
        train_problems = train_problems[:args.train_size]
    
    # Save files
    train_file = output_dir / "train_problems.jsonl"
    eval_file = output_dir / "eval_problems.jsonl"
    
    save_problems(train_problems, train_file)
    save_problems(eval_problems, eval_file)
    
    print(f"Created {len(train_problems)} training problems: {train_file}")
    print(f"Created {len(eval_problems)} evaluation problems: {eval_file}")
    print()
    print("Example training problem:")
    print(json.dumps(train_problems[0], indent=2))
    print()
    print("To use this data for training:")
    print(f"python examples/train_svs.py --train_data {train_file} --eval_data {eval_file}")


if __name__ == "__main__":
    main()