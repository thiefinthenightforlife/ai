"""
Reward Model Training - Train a classifier to predict human preferences.
This model learns to score (prompt, response) pairs based on human preferences.
Used as the reward signal in PPO fine-tuning.
"""
import json
import pickle
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2TokenizerFast, GPT2Model
from pathlib import Path
from tqdm import tqdm
import numpy as np


class PreferenceDataset(Dataset):
    """Dataset for preference pairs"""
    
    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.tokenizer.pad_token = self.tokenizer.eos_token  # Set pad token
        self.max_length = max_length
        self.samples = []
        
        with open(jsonl_path, 'r') as f:
            for line in f:
                self.samples.append(json.loads(line))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample['prompt']
        resp_a = sample['response_a']
        resp_b = sample['response_b']
        pref = sample['preference']  # 0 = prefer A, 1 = prefer B
        
        # Tokenize (prompt + response) pairs
        text_a = f"{prompt} {resp_a}"
        text_b = f"{prompt} {resp_b}"
        
        enc_a = self.tokenizer.encode_plus(
            text_a, truncation=True, max_length=self.max_length,
            padding='max_length', return_tensors='pt'
        )
        enc_b = self.tokenizer.encode_plus(
            text_b, truncation=True, max_length=self.max_length,
            padding='max_length', return_tensors='pt'
        )
        
        return {
            'input_ids_a': enc_a['input_ids'].squeeze(0),
            'attention_mask_a': enc_a['attention_mask'].squeeze(0),
            'input_ids_b': enc_b['input_ids'].squeeze(0),
            'attention_mask_b': enc_b['attention_mask'].squeeze(0),
            'preference': torch.tensor(pref, dtype=torch.long),
        }


class RewardModel(nn.Module):
    """Reward model: scores (prompt, response) pairs"""
    
    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.encoder = GPT2Model.from_pretrained('gpt2')
        self.scorer = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1),  # Output scalar reward
        )
    
    def forward(self, input_ids, attention_mask):
        """Score a (prompt, response) pair"""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state[:, -1, :]  # Use [EOS] token
        reward = self.scorer(hidden)
        return reward.squeeze(-1)


def train_reward_model(
    preferences_path: str = "data/preferences/preferences.jsonl",
    output_path: str = "outputs/checkpoints/reward_model.pt",
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
):
    """Train reward model on preference pairs"""
    print("\n" + "="*60)
    print("REWARD MODEL TRAINING")
    print("="*60 + "\n")
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Load data
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token  # Set pad token
    dataset = PreferenceDataset(preferences_path, tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    print(f"Loaded {len(dataset)} preference pairs")
    
    # Model setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = RewardModel().to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {device}\n")
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            # Score both responses
            reward_a = model(
                batch['input_ids_a'].to(device),
                batch['attention_mask_a'].to(device)
            )
            reward_b = model(
                batch['input_ids_b'].to(device),
                batch['attention_mask_b'].to(device)
            )
            
            # Preference loss: log-sigmoid of reward difference
            # reward_preferred - reward_other should be > 0
            pref = batch['preference'].to(device)
            
            # If pref==0, prefer A (reward_a > reward_b)
            # If pref==1, prefer B (reward_b > reward_a)
            loss_a = torch.nn.functional.logsigmoid(reward_a - reward_b)
            loss_b = torch.nn.functional.logsigmoid(reward_b - reward_a)
            
            loss = -((1 - pref.float()) * loss_a + pref.float() * loss_b).mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Accuracy
            predictions = (reward_a > reward_b).long()
            correct += (predictions == (1 - pref)).sum().item()
            total += pref.size(0)
            
            acc = 100 * correct / total if total > 0 else 0
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{acc:.1f}%'})
        
        avg_loss = total_loss / len(loader)
        avg_acc = 100 * correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={avg_acc:.1f}%\n")
    
    # Save model
    torch.save({'model_state_dict': model.state_dict()}, output_path)
    print(f"✓ Reward model saved to {output_path}\n")
    
    return model


if __name__ == '__main__':
    # Generate preferences first
    from generate_preferences import generate_preference_dataset
    generate_preference_dataset()
    
    # Train reward model
    train_reward_model()
