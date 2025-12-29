"""
RLHF Validation - Compare pre-PPO vs post-PPO model outputs
"""
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import json


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load a model from checkpoint"""
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval()


def generate(model, prompt: str, tokenizer, device: str = "cuda", max_length: int = 80) -> str:
    """Generate text from a model"""
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=max_length,
            num_return_sequences=1,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    print("="*70)
    print("RLHF VALIDATION: Pre-PPO vs Post-PPO Models")
    print("="*70 + "\n")
    
    # Load both models
    print("Loading models...")
    model_pre = load_model("outputs/checkpoints/pretrained_gpt2_final.pt", device)
    model_post = load_model("outputs/checkpoints/pretrained_gpt2_ppo.pt", device)
    print("✓ Models loaded\n")
    
    # Test prompts
    test_prompts = [
        "Machine learning is",
        "The future of AI will",
        "To learn programming, you should",
        "Climate change is a",
        "What is the meaning of life?",
    ]
    
    results = []
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"Test {i}: \"{prompt}\"")
        print("-" * 70)
        
        # Generate from pre-PPO model
        response_pre = generate(model_pre, prompt, tokenizer, device)
        response_pre_clean = response_pre.replace(prompt, "").strip()
        
        # Generate from post-PPO model
        response_post = generate(model_post, prompt, tokenizer, device)
        response_post_clean = response_post.replace(prompt, "").strip()
        
        print(f"Pre-PPO:  {response_pre_clean[:80]}")
        print(f"Post-PPO: {response_post_clean[:80]}")
        print()
        
        results.append({
            "prompt": prompt,
            "pre_ppo": response_pre_clean,
            "post_ppo": response_post_clean
        })
    
    # Save results
    with open("outputs/rlhf_validation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("="*70)
    print(f"✓ Validation complete. Results saved to outputs/rlhf_validation_results.json")
    print("="*70)


if __name__ == '__main__':
    main()
