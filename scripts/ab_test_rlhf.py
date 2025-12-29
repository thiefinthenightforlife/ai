"""
A/B Test for RLHF: compare pre-PPO vs post-PPO using the trained reward model.
Saves results to outputs/ab_test_results.json
"""
import torch
import json
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from train_reward_model import RewardModel
from pathlib import Path


def load_policy(checkpoint_path: str, device: str):
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    return model.to(device).eval()


def load_reward_model(checkpoint_path: str, device: str):
    rm = RewardModel()
    ckpt = torch.load(checkpoint_path, map_location=device)
    rm.load_state_dict(ckpt['model_state_dict'])
    return rm.to(device).eval()


def compute_reward(reward_model, tokenizer, prompt: str, response: str, device: str):
    text = f"{prompt} {response}"
    enc = tokenizer(text, truncation=True, padding=True, max_length=512, return_tensors='pt')
    input_ids = enc['input_ids'].to(device)
    attn = enc['attention_mask'].to(device)
    with torch.no_grad():
        r = reward_model(input_ids, attn)
    return float(r.item())


def generate_samples(policy_model, tokenizer, prompt: str, device: str, num_samples: int = 3, max_new: int = 50):
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    with torch.no_grad():
        outs = policy_model.generate(
            input_ids,
            max_length=input_ids.shape[1] + max_new,
            num_return_sequences=num_samples,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    texts = [tokenizer.decode(o, skip_special_tokens=True) for o in outs]
    # strip prompt prefix
    return [t.replace(prompt, '').strip() for t in texts]


def run_ab_test():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token

    # Paths
    pre_ckpt = Path('outputs/checkpoints/pretrained_gpt2_final.pt')
    post_ckpt = Path('outputs/checkpoints/pretrained_gpt2_ppo.pt')
    reward_ckpt = Path('outputs/checkpoints/reward_model.pt')
    out_path = Path('outputs/ab_test_results.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load models
    print('Loading models...')
    model_pre = load_policy(pre_ckpt, device)
    model_post = load_policy(post_ckpt, device)
    reward_model = load_reward_model(reward_ckpt, device)
    print('Models loaded. Running A/B test...')

    prompts = [
        'Machine learning is',
        'The future of AI will',
        'To learn programming, you should',
        'Climate change is a',
        'What is the meaning of life?'
    ]

    results = {'summary': {'pre_wins': 0, 'post_wins': 0, 'ties': 0}, 'per_prompt': []}

    for prompt in prompts:
        pre_samples = generate_samples(model_pre, tokenizer, prompt, device, num_samples=3)
        post_samples = generate_samples(model_post, tokenizer, prompt, device, num_samples=3)

        # Score best sample per model (max reward)
        pre_scores = [compute_reward(reward_model, tokenizer, prompt, s, device) for s in pre_samples]
        post_scores = [compute_reward(reward_model, tokenizer, prompt, s, device) for s in post_samples]

        best_pre_idx = int(max(range(len(pre_scores)), key=lambda i: pre_scores[i]))
        best_post_idx = int(max(range(len(post_scores)), key=lambda i: post_scores[i]))

        best_pre_score = pre_scores[best_pre_idx]
        best_post_score = post_scores[best_post_idx]

        if abs(best_pre_score - best_post_score) < 1e-6:
            winner = 'tie'
            results['summary']['ties'] += 1
        elif best_post_score > best_pre_score:
            winner = 'post'
            results['summary']['post_wins'] += 1
        else:
            winner = 'pre'
            results['summary']['pre_wins'] += 1

        results['per_prompt'].append({
            'prompt': prompt,
            'pre_samples': [{'text': s, 'score': sc} for s, sc in zip(pre_samples, pre_scores)],
            'post_samples': [{'text': s, 'score': sc} for s, sc in zip(post_samples, post_scores)],
            'best_pre_index': best_pre_idx,
            'best_post_index': best_post_idx,
            'best_pre_score': best_pre_score,
            'best_post_score': best_post_score,
            'winner': winner
        })

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print('\nA/B Test Complete:')
    print(f"  Pre wins: {results['summary']['pre_wins']}")
    print(f"  Post wins: {results['summary']['post_wins']}")
    print(f"  Ties: {results['summary']['ties']}")
    print(f"Results saved to {out_path}\n")

    return results


if __name__ == '__main__':
    run_ab_test()
