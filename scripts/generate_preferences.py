"""
Preference Data Generator - Create synthetic preference pairs for RLHF training.
Generates diverse prompts with two responses and a preference label.
Output: data/preferences/preferences.jsonl
"""
import json
from pathlib import Path
from typing import List, Tuple

PROMPT_TEMPLATES = [
    "Explain how to {task}",
    "What are the benefits of {topic}?",
    "How can I improve my {skill}?",
    "Describe {concept} in simple terms",
    "What is the best way to {goal}?",
    "Tell me about {subject}",
    "Why is {topic} important?",
    "How does {mechanism} work?",
]

TASKS = ["write code", "cook a meal", "learn math", "stay healthy", "be productive"]
TOPICS = ["AI", "climate change", "education", "technology", "science"]
SKILLS = ["programming", "writing", "public speaking", "time management"]
CONCEPTS = ["quantum computing", "machine learning", "blockchain", "dark matter"]
GOALS = ["my career", "my health", "my finances"]
SUBJECTS = ["ancient Egypt", "World War 2", "the solar system", "Renaissance art"]
MECHANISMS = ["photosynthesis", "gravity", "the internet", "DNA replication"]

def generate_diverse_prompts(n: int = 100) -> List[str]:
    """Generate diverse prompts"""
    import random
    prompts = []
    
    for template in PROMPT_TEMPLATES:
        if "{task}" in template:
            prompts.extend([template.format(task=t) for t in TASKS[:n//len(PROMPT_TEMPLATES)]])
        elif "{topic}" in template:
            prompts.extend([template.format(topic=t) for t in TOPICS[:n//len(PROMPT_TEMPLATES)]])
        elif "{skill}" in template:
            prompts.extend([template.format(skill=s) for s in SKILLS[:n//len(PROMPT_TEMPLATES)]])
        elif "{concept}" in template:
            prompts.extend([template.format(concept=c) for c in CONCEPTS[:n//len(PROMPT_TEMPLATES)]])
        elif "{goal}" in template:
            prompts.extend([template.format(goal=g) for g in GOALS[:n//len(PROMPT_TEMPLATES)]])
        elif "{subject}" in template:
            prompts.extend([template.format(subject=s) for s in SUBJECTS[:n//len(PROMPT_TEMPLATES)]])
        elif "{mechanism}" in template:
            prompts.extend([template.format(mechanism=m) for m in MECHANISMS[:n//len(PROMPT_TEMPLATES)]])
    
    return prompts[:n]


def generate_response_pairs() -> List[Tuple[str, str, int]]:
    """Generate synthetic response pairs with preference labels"""
    pairs = [
        ("Short and clear", "Long and rambling", 0),
        ("Helpful and actionable", "Vague and unclear", 0),
        ("Well-structured", "Disorganized", 0),
        ("Accurate information", "Misleading content", 0),
        ("Professional tone", "Rude tone", 0),
        ("Specific examples", "No examples", 0),
        ("Concise answer", "Repetitive answer", 0),
    ]
    return pairs


def generate_preference_dataset(output_path: str = "data/preferences/preferences.jsonl", n_samples: int = 500):
    """Generate synthetic RLHF preference dataset"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    prompts = generate_diverse_prompts(n_samples)
    response_pairs = generate_response_pairs()
    
    with open(output_path, 'w') as f:
        import random
        for i, prompt in enumerate(prompts):
            resp_a, resp_b, pref = random.choice(response_pairs)
            record = {
                'prompt': prompt,
                'response_a': f"{resp_a} response to: {prompt}",
                'response_b': f"{resp_b} response to: {prompt}",
                'preference': pref,  # 0 = prefer A, 1 = prefer B
            }
            f.write(json.dumps(record) + '\n')
    
    print(f"✓ Generated {n_samples} preference pairs in {output_path}")


if __name__ == '__main__':
    generate_preference_dataset(n_samples=500)
