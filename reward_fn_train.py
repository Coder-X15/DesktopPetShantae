# script to train the reward function MLP (3-class: neutral / positive / negative)
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from gensim.models import KeyedVectors
from gensim.models.fasttext import FastTextKeyedVectors
from sklearn.metrics import classification_report, confusion_matrix

from utils import preprocess

HERE = Path(__file__).resolve().parent
wv: FastTextKeyedVectors = KeyedVectors.load(str(HERE / 'vectors.wordvectors'))

EMBEDDING_SIZE = 50
CLASS_NAMES = ['neutral', 'positive', 'negative']           # index order = model output order
LABEL_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}
HIDDEN_SIZE = 64

DATASET_PATH = 'datasets/reward_dataset.csv'
PROBE_PATH = 'datasets/negation_probe_set_3class.csv'       # optional, skipped if missing
CHECKPOINT_PATH = HERE / 'value_function.pth'


# --------------------------------------------------------------------------- embeddings (unchanged logic)
def sentence_embedding(sentence: str) -> torch.Tensor:
    ''' generates sentence embeddings '''
    tokens = preprocess(sentence)
    counter = 0
    result = torch.zeros((EMBEDDING_SIZE,))
    if not tokens:                       # guard: empty sentence would make .sum(axis=0) return a scalar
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


# --------------------------------------------------------------------------- data
def load_dataset(path: str, batch_size: int = 32, seed: int = 42):
    ''' loads the CSV, splits 80/10/10, standardises with TRAIN statistics only.
        returns: train_dl, val_dl, test_dl, mean, std '''
    df = pd.read_csv(HERE / path).dropna(subset=['text', 'label'])
    unknown = sorted(set(df['label']) - set(LABEL_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown reward labels: {unknown}")

    y = torch.tensor([LABEL_TO_INDEX[l] for l in df['label']], dtype=torch.long)
    X = torch.vstack([sentence_embedding(t) for t in df['text']]).float()

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    n_train, n_val = int(0.8 * len(X)), int(0.1 * len(X))
    tr, va, te = perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]

    # summed embeddings scale with sentence length, so standardise (train stats only, no leakage)
    mean = X[tr].mean(dim=0)
    std = X[tr].std(dim=0).clamp_min(1e-6)
    X = (X - mean) / std

    def make(idx, shuffle):
        return data.DataLoader(data.TensorDataset(X[idx], y[idx]), batch_size=batch_size, shuffle=shuffle)

    print("split sizes (train/val/test):", len(tr), len(va), len(te))
    for name, idx in [("train", tr), ("val", va), ("test", te)]:
        counts = torch.bincount(y[idx], minlength=3).tolist()
        print(f"  {name} class counts {dict(zip(CLASS_NAMES, counts))}")
    return make(tr, True), make(va, False), make(te, False), mean, std


# --------------------------------------------------------------------------- model
class RewardFn(nn.Module):
    ''' 3-class MLP. forward() returns raw LOGITS; use predict_proba() for probabilities. '''

    def __init__(self, in_dim: int = EMBEDDING_SIZE, hidden: int = HIDDEN_SIZE,
                 n_classes: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.softmax(self(x), dim=-1)


# --------------------------------------------------------------------------- training / evaluation
def run_epoch(model, dataloader, device, loss_function, optimizer=None):
    ''' one pass over a dataloader. trains if an optimizer is given, otherwise evaluates. '''
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.enable_grad() if training else torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = loss_function(logits, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * inputs.size(0)       # loss.item() is a batch mean -> scale back up
            correct += (logits.argmax(dim=1) == targets).sum().item()
            n += inputs.size(0)
    return total_loss / n, correct / n


def train(n_epochs, train_dataloader, val_dataloader, model, device, optimizer, loss_function, patience=15):
    ''' trains with early stopping on validation loss; restores the best weights at the end. '''
    best_val, best_state, bad_epochs = float('inf'), copy.deepcopy(model.state_dict()), 0
    for epoch in range(n_epochs):
        tr_loss, tr_acc = run_epoch(model, train_dataloader, device, loss_function, optimizer)
        va_loss, va_acc = run_epoch(model, val_dataloader, device, loss_function)
        print(f"Epoch {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}")

        if va_loss < best_val - 1e-4:
            best_val, best_state, bad_epochs = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch} (best val loss {best_val:.4f})")
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_all(model, dataloader, device):
    ''' per-sample predictions and targets (argmax is taken per row, dim=1) '''
    model.eval()
    preds, trues = [], []
    for inputs, targets in dataloader:
        logits = model(inputs.to(device))
        preds.extend(logits.argmax(dim=1).cpu().tolist())
        trues.extend(targets.tolist())
    return trues, preds


@torch.no_grad()
def evaluate_probe(model, mean, std, device, path: str = PROBE_PATH):
    ''' runs the hand-written negation minimal-pair probe set, if present '''
    fp = HERE / path
    if not fp.exists():
        print(f"\n(probe set not found at {fp}, skipping)")
        return
    df = pd.read_csv(fp)
    X = torch.vstack([sentence_embedding(t) for t in df['text']]).float()
    X = (X - mean) / std
    probs = model.predict_proba(X.to(device)).cpu()
    preds = probs.argmax(dim=1)
    y = torch.tensor([LABEL_TO_INDEX[l] for l in df['label']])
    acc = (preds == y).float().mean().item()
    print(f"\nProbe set accuracy: {acc:.3f} ({int((preds == y).sum())}/{len(df)})")
    for i in torch.nonzero(preds != y).flatten().tolist():
        print(f"  [{df['group'][i]}] expected {df['label'][i]:8s} got {CLASS_NAMES[preds[i]]:8s} | {df['text'][i]}")


# --------------------------------------------------------------------------- reward mapping + inference helpers
def reward_from_probability(proba_vec: torch.Tensor) -> float:
    ''' proba_vec = [P(neutral), P(positive), P(negative)] -> soft reward in [-1, 1].
        near 0 when the follow-up is neutral, so it also works as a "skip update" signal. '''
    if not torch.isclose(proba_vec.sum(), torch.tensor(1.0, device=proba_vec.device), atol=1e-3):
        raise ValueError("expected a probability vector that sums to 1")
    return float(proba_vec[LABEL_TO_INDEX['positive']] - proba_vec[LABEL_TO_INDEX['negative']])


def load_reward_model(path=CHECKPOINT_PATH, device='cpu'):
    ''' loads the frozen reward model together with its normalisation statistics '''
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = RewardFn(hidden=ckpt['hidden']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)                            # frozen
    return model, ckpt['mean'].to(device), ckpt['std'].to(device)


@torch.no_grad()
def score_sentence(model, mean, std, sentence: str, device='cpu'):
    ''' returns (reward, probabilities) for one follow-up message '''
    x = (sentence_embedding(sentence).float().to(device) - mean) / std
    proba = model.predict_proba(x.unsqueeze(0))[0]
    return reward_from_probability(proba), proba


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    set_global_seed(42)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    train_dl, val_dl, test_dl, mean, std = load_dataset(DATASET_PATH)

    model = RewardFn().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()            # expects logits + class-index targets

    model = train(n_epochs=300, train_dataloader=train_dl, val_dataloader=val_dl,
                  model=model, device=device, optimizer=optimizer, loss_function=loss_function)

    actuals, predictions = predict_all(model, test_dl, device)
    print("\nTest metrics:\n==========")
    print(classification_report(actuals, predictions, labels=[0, 1, 2],
                                target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted; order: neutral, positive, negative)\n==============")
    print(confusion_matrix(actuals, predictions, labels=[0, 1, 2]))

    evaluate_probe(model, mean, std, device)

    torch.save({'state_dict': model.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(),
                'hidden': HIDDEN_SIZE, 'classes': CLASS_NAMES}, CHECKPOINT_PATH)
    print(f"\nSaved checkpoint to {CHECKPOINT_PATH}")