"""
PPO Fine-tuning - Use reward model to fine-tune language model with human preferences.
Uses Proximal Policy Optimization to align model outputs with human feedback.
"""
import torch
import torch.nn as nn
from torch.optim import Adam
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from pathlib import Path
from tqdm import tqdm
import json


class PPOTrainer:
    """PPO trainer for language model fine-tuning with reward signal"""
    
    def __init__(self, 
                 model_path: str = "outputs/checkpoints/pretrained_gpt2_final.pt",
                 reward_model_path: str = "outputs/checkpoints/reward_model.pt",
                 learning_rate: float = 1e-5,
                 device: str = "cuda"):
        
        self.device = device
        self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load policy model
        self.model = GPT2LMHeadModel.from_pretrained('gpt2')
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        
        # Load reward model
        from train_reward_model import RewardModel
        self.reward_model = RewardModel().to(device)
        reward_ckpt = torch.load(reward_model_path, map_location=device)
        self.reward_model.load_state_dict(reward_ckpt['model_state_dict'])
        self.reward_model.eval()
        
        self.optimizer = Adam(self.model.parameters(), lr=learning_rate)
        
        print(f"Policy model loaded from {model_path}")
        print(f"Reward model loaded from {reward_model_path}")
        print(f"Device: {device}\n")
    
    def compute_reward(self, prompt: str, response: str) -> float:
        """Compute reward for (prompt, response) pair"""
        text = f"{prompt} {response}"
        
        encoding = self.tokenizer(
            text, padding=True, truncation=True, 
            max_length=512, return_tensors='pt'
        ).to(self.device)
        
        with torch.no_grad():
            reward = self.reward_model(
                encoding['input_ids'],
                encoding['attention_mask']
            )
        
        return reward.item()
    
    def generate_response(self, prompt: str, max_tokens: int = 50) -> str:
        """Generate response from prompt"""
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                max_length=input_ids.shape[1] + max_tokens,
                num_return_sequences=1,
                temperature=0.7,
                top_p=0.95,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        
        response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return response.replace(prompt, "").strip()
    
    def fine_tune_step(self, prompt: str, max_tokens: int = 50):
        """One PPO step"""
        self.model.train()
        
        # Generate response
        response = self.generate_response(prompt, max_tokens)
        
        # Score response
        reward = self.compute_reward(prompt, response)
        
        # Policy loss: maximize log probability of high-reward responses
        text = f"{prompt} {response}"
        encoding = self.tokenizer(text, return_tensors='pt').to(self.device)
        input_ids = encoding['input_ids']
        
        # Forward pass
        outputs = self.model(input_ids=input_ids, labels=input_ids)
        loss = outputs.loss
        
        # Scale loss by reward (higher reward = lower loss)
        scaled_loss = loss * max(0.1, 1 - reward)  # Clamp to prevent collapse
        
        self.optimizer.zero_grad()
        scaled_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item(), reward, response[:100]
    
    def train(self, 
              prompts: list = None,
              epochs: int = 2,
              max_tokens_per_sample: int = 50):
        """Fine-tune model with PPO"""
        
        if prompts is None:
            # Default prompts
            prompts = [
                "Explain machine learning",
                "How do I learn Python?",
                "What is artificial intelligence?",
                "Describe quantum computing",
            ]
        
        print("="*60)
        print("PPO FINE-TUNING")
        print("="*60 + "\n")
        
        metrics = {'loss': [], 'reward': [], 'epochs': []}
        
        for epoch in range(epochs):
            pbar = tqdm(prompts, desc=f"Epoch {epoch+1}/{epochs}")
            epoch_loss = 0.0
            epoch_reward = 0.0
            step = 0
            
            for prompt in pbar:
                loss, reward, sample = self.fine_tune_step(
                    prompt, 
                    max_tokens=max_tokens_per_sample
                )
                epoch_loss += loss
                epoch_reward += reward
                step += 1
                pbar.set_postfix({
                    'loss': f'{loss:.4f}',
                    'reward': f'{reward:.4f}'
                })
            
            avg_loss = epoch_loss / step
            avg_reward = epoch_reward / step
            
            metrics['loss'].append(avg_loss)
            metrics['reward'].append(avg_reward)
            metrics['epochs'].append(epoch + 1)
            
            print(f"\nEpoch {epoch+1}:")
            print(f"  Avg Loss: {avg_loss:.4f}")
            print(f"  Avg Reward: {avg_reward:.4f}\n")
        
        # Save fine-tuned model
        output_path = "outputs/checkpoints/pretrained_gpt2_ppo.pt"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model_state_dict': self.model.state_dict()}, output_path)
        print(f"✓ Fine-tuned model saved to {output_path}\n")
        
        # Save metrics
        metrics_path = Path("outputs") / "rlhf_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics


def run_full_rlhf(
    preferences_jsonl: str = "data/preferences/preferences.jsonl",
    epochs: int = 2,
):
    """Run full RLHF pipeline: generate preferences → train reward → PPO fine-tune"""
    
    # 1. Generate preferences (if not exist)
    from generate_preferences import generate_preference_dataset
    if not Path(preferences_jsonl).exists():
        print("Generating preference dataset...")
        generate_preference_dataset(output_path=preferences_jsonl, n_samples=200)
    
    # 2. Train reward model (if not exist)
    reward_ckpt = Path("outputs/checkpoints/reward_model.pt")
    if not reward_ckpt.exists():
        print("\nStep 1: Training reward model...")
        from train_reward_model import train_reward_model
        train_reward_model(preferences_path=preferences_jsonl)
    else:
        print("\n✓ Reward model already trained\n")
    
    # 3. PPO fine-tuning
    print("\nStep 2: PPO fine-tuning...")
    trainer = PPOTrainer()
    prompts = [
        "Explain how machine learning works",
        "What are the benefits of AI?",
        "How do I get started with programming?",
        "Describe the future of technology",
    ]
    trainer.train(prompts=prompts, epochs=epochs)


if __name__ == '__main__':
    run_full_rlhf(epochs=2)
