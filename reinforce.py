import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from gensim.models import KeyedVectors
from utils import preprocess

# == some settings === #
torch.manual_seed(42)

# === globals for use === #
SAMPLE_LIMIT = 5 # number of states to sample before policy gradient is computed
EMBEDDING_SIZE = 50 # text embedding size
MODEL_DIR = Path(__file__).resolve().parent
wv = KeyedVectors.load(str(MODEL_DIR / 'vectors.wordvectors'))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(50, 30)
        self.act1 = nn.Tanh()
        self.fc2 = nn.Linear(30, 3)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act1(x)
        x = self.fc2(x)
        return x


class ReinforcePolicyAgent:
    def __init__(self, model_save_path: str | None = None):
        requested_path = Path(model_save_path) if model_save_path else Path("agent.pth")
        self.model_save_path = requested_path if requested_path.is_absolute() else MODEL_DIR / requested_path
        self.agent = Policy()
        if self.model_save_path.exists():
            self.agent.load_state_dict(torch.load(self.model_save_path, map_location='cpu'))
        self.optimizer = optim.Adam(self.agent.parameters(), lr=1e-3)
        self.log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []
        self.entropies: list[torch.Tensor] = []
        self.counter = 0

    def __sentence_embedding(self, sentence : str) -> torch.Tensor:
        ''' generates sentence embeddings '''
        tokens = preprocess(sentence)
        counter = 0
        result = torch.zeros((EMBEDDING_SIZE,))
        for token in tokens:
            value = torch.tensor([torch.pi/2**(counter//2)])
            if counter % 2 == 0:
                value = torch.sin(value).item()
            else:
                value = torch.cos(value).item()
            offset = torch.full((EMBEDDING_SIZE,), value)
            try:
                result = torch.vstack([result, offset * (-1)**counter + wv[token]])
            except KeyError:
                result = torch.vstack([result, offset * (-1)**counter])
            counter += 1
        return result.sum(axis=0)

    def predict(self, input : str):
        embd = self.__sentence_embedding(input)
        logits = self.agent(embd)
        sampler = torch.distributions.Categorical(logits=logits)
        action = sampler.sample()
        self.log_probs.append(sampler.log_prob(action))
        self.entropies.append(sampler.entropy())
        self.counter += 1
        return action.item()

    def reinforce(self, reward: float) -> None:
        if not self.log_probs:
            raise RuntimeError("predict() must be called before reinforce().")
        if reward not in (-1, 1):
            raise ValueError("reward must be -1 or 1.")

        self.rewards.append(float(reward))
        if len(self.rewards) != len(self.log_probs):
            raise RuntimeError("Each predicted action must receive exactly one reward.")

        if len(self.rewards) >= SAMPLE_LIMIT:
            self.update_policy()

    def update_policy(self) -> None:
        print("Updating policy...")
        if not self.rewards:
            return
        print("Updating policy...")
        rewards = torch.tensor(self.rewards, dtype=torch.float32)
        log_probs = torch.stack(self.log_probs)
        entropies = torch.stack(self.entropies)
        loss = -(rewards * log_probs).mean() - 0.01 * entropies.mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
        self.optimizer.step()

        self.log_probs.clear()
        self.rewards.clear()
        self.entropies.clear()
        self.counter = 0
        self.save()

    def save(self) -> None:
        torch.save(self.agent.state_dict(), self.model_save_path)
