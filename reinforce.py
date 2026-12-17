import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from gensim.models import KeyedVectors

from utils import preprocess

# === globals for use === #
SAMPLE_LIMIT = 5        # number of rewarded interactions to collect before one policy-gradient step
EMBEDDING_SIZE = 50     # text embedding size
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
    '''
    Contextual-bandit REINFORCE agent with delayed rewards.

    Usage pattern (one step per user message):
        agent.reinforce(r)     # r = reward for the PREVIOUS prediction (skip on the first message)
        a = agent.predict(text)  # new prediction, which will be rewarded by the NEXT message
    '''

    def __init__(self,
                 model_save_path: str | None = None,
                 lr: float = 1e-3,
                 entropy_coef: float = 0.01,
                 sample_limit: int = SAMPLE_LIMIT,
                 seed: int | None = None):
        # no global seed by default: a fixed seed would make the sampled actions repeat identically
        # every time the app is launched, which defeats exploration
        if seed is not None:
            torch.manual_seed(seed)

        requested_path = Path(model_save_path) if model_save_path else Path("agent.pth")
        self.model_save_path = requested_path if requested_path.is_absolute() else MODEL_DIR / requested_path
        self.entropy_coef = entropy_coef
        self.sample_limit = sample_limit

        self.agent = Policy()
        self.optimizer = optim.Adam(self.agent.parameters(), lr=lr)
        self._load()

        # these three lists always have the same length: a sample enters them only once it has a reward
        self.log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []
        self.entropies: list[torch.Tensor] = []
        # the latest prediction, waiting for the user's next message to be turned into a reward
        self._pending: tuple[torch.Tensor, torch.Tensor] | None = None
        self.counter = 0    # predictions made since the last update

    # ------------------------------------------------------------------ embeddings
    def _sentence_embedding(self, sentence: str) -> torch.Tensor:
        ''' generates sentence embeddings '''
        tokens = preprocess(sentence)
        counter = 0
        result = torch.zeros((EMBEDDING_SIZE,))
        if not tokens:      # guard: with no tokens, .sum(axis=0) on a 1-D tensor returns a scalar
            return result
        for token in tokens:
            value = torch.tensor([torch.pi / 2 ** (counter // 2)])
            if counter % 2 == 0:
                value = torch.sin(value).item()
            else:
                value = torch.cos(value).item()
            offset = torch.full((EMBEDDING_SIZE,), value)
            try:
                result = torch.vstack([result, offset * (-1) ** counter + wv[token]])
            except KeyError:
                result = torch.vstack([result, offset * (-1) ** counter])
            counter += 1
        return result.sum(axis=0)

    # ------------------------------------------------------------------ acting and learning
    def predict(self, input: str) -> int:
        ''' samples an intent from the policy and remembers it until its reward arrives '''
        embd = self._sentence_embedding(input).float()
        logits = self.agent(embd)
        sampler = torch.distributions.Categorical(logits=logits)
        action = sampler.sample()
        # overwrites any prediction that never got a reward (e.g. the very first message)
        self._pending = (sampler.log_prob(action), sampler.entropy())
        self.counter += 1
        return action.item()

    def reinforce(self, reward: float) -> None:
        ''' attaches `reward` to the most recent prediction; updates once enough samples are collected '''
        if self._pending is None:
            raise RuntimeError("predict() must be called before reinforce().")

        log_prob, entropy = self._pending
        self._pending = None

        reward = float(reward)
        if not math.isfinite(reward):
            return      # drop samples with a broken reward instead of poisoning the batch

        self.log_probs.append(log_prob)
        self.entropies.append(entropy)
        self.rewards.append(reward)

        if len(self.rewards) >= self.sample_limit:
            self.update_policy()

    def update_policy(self) -> None:
        ''' one REINFORCE step on the rewarded samples collected so far '''
        # an unrewarded pending prediction is dropped: its graph refers to the pre-update weights,
        # so it could not be back-propagated after optimizer.step() anyway
        self._pending = None
        if not self.rewards:
            return

        rewards = torch.tensor(self.rewards, dtype=torch.float32)
        log_probs = torch.stack(self.log_probs)
        entropies = torch.stack(self.entropies)
        loss = -(rewards * log_probs).mean() - self.entropy_coef * entropies.mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
        self.optimizer.step()
        print(f"Updated policy on {len(self.rewards)} samples (mean reward {rewards.mean().item():+.3f})")

        self.log_probs.clear()
        self.rewards.clear()
        self.entropies.clear()
        self.counter = 0
        self.save()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        if not self.model_save_path.exists():
            return
        ckpt = torch.load(self.model_save_path, map_location='cpu', weights_only=True)
        if isinstance(ckpt, dict) and 'policy' in ckpt:
            self.agent.load_state_dict(ckpt['policy'])
            if 'optimizer' in ckpt:
                self.optimizer.load_state_dict(ckpt['optimizer'])
        else:   # legacy checkpoint: a bare state_dict (e.g. from supervised pre-training)
            self.agent.load_state_dict(ckpt)

    def save(self) -> None:
        ''' saves policy and optimizer state; written to a temp file first so a crash can't corrupt it '''
        tmp_path = self.model_save_path.with_suffix('.tmp')
        torch.save({'policy': self.agent.state_dict(),
                    'optimizer': self.optimizer.state_dict()}, tmp_path)
        os.replace(tmp_path, self.model_save_path)