# script to train reward function MLP
import torch
import torch.nn as nn
import torch.utils.data as data
import torch.optim as optim
from utils import preprocess
from gensim.models import KeyedVectors
from gensim.models.fasttext import FastTextKeyedVectors
import os
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import numpy as np
import random


wv : FastTextKeyedVectors = KeyedVectors.load(os.path.join(Path(__file__).resolve().parent, 'vectors.wordvectors'))

EMBEDDING_SIZE=50
LABEL_TO_TARGET = {'complaint': 0, 'not_complaint': 1}

def sentence_embedding(sentence : str) -> torch.Tensor:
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

def load_dataset(path: str) -> tuple[data.DataLoader, data.DataLoader, data.DataLoader]:
    ''' loads dataset, splits into train, validation and test split '''
    fp = os.path.join(Path(__file__).resolve().parent, path)
    df = pd.read_csv(fp)
    labels = df['label'].map(LABEL_TO_TARGET)
    if labels.isna().any():
        unknown = sorted(df.loc[labels.isna(), 'label'].dropna().unique())
        raise ValueError(f"Unknown reward labels: {unknown}")
    df['label'] = labels.astype(np.int64)
    y = torch.tensor(df['label'].to_numpy())
    X = torch.vstack([sentence_embedding(x) for x in df['text']])
    tensor_dataset = data.TensorDataset(X, y)

    seed = torch.Generator().manual_seed(42)
    train_split, val_split, test_split = data.random_split(
        tensor_dataset,
        lengths=[0.8, 0.1, 0.1],
        generator=seed
    )

    train_dl, val_dl, test_dl = [data.DataLoader(x) for x in [train_split, val_split, test_split]]
    return train_dl, val_dl, test_dl



class RewardFn(nn.Module):

    def __init__(self) -> None:
        ''' constructor '''
        super().__init__()
        self.l1 = nn.Linear(50, 5)
        # self.l2 = nn.Sigmoid()
        # # self.l3 = nn.Linear(5, 5)
        self.l4 = nn.Tanh()
        self.l5 = nn.Linear(5, 1)
        self.l6 = nn.Sigmoid()
    
    def forward(self, x : torch.Tensor) -> torch.Tensor:
        ''' forward feeding '''
        x = self.l1(x)  # (1, 100) -> (1, 100)
        # x = self.l2(x)
        # x = self.l3(x)  # (1, 100) -> (1, 30)  <-- Likely missing or overwritten
        x = self.l4(x)
        x = self.l5(x)  # (1, 30)  -> (1, 1)
        x = self.l6(x)
        return x


def train(
        n_epochs : int,
        train_dataloader : torch.utils.data.DataLoader,
        val_dataloader : torch.utils.data.DataLoader,
        model : nn.Module,
        device: torch.DeviceObjType,
        optimizer : optim.Optimizer,
        loss_function : nn.Module
        ):
    ''' trains the model for n epochs using the given dataset'''
    for i in range(n_epochs):
        running_loss = 0.0 # to calculate epoch loss

        model.train()

        for inputs, targets in train_dataloader:

            inputs = inputs.to(device)
            targets = targets.to(device=device, dtype=torch.float32).view(-1, 1)

            # core steps
            optimizer.zero_grad() # reset gradients
            outputs = model(inputs) # compute prediction
            loss = loss_function(outputs, targets) # compute loss
            loss.backward() # compute gradients
            optimizer.step() # update weights

            # loss.item() is always an average for the supplied batch, so
            # we scale up the loss item by the batch size to get the total
            # loss in that step
            running_loss +=  loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_dataloader.dataset)

        # logging
        print(f"Epoch {i} loss: ", epoch_loss, end=" ")
        evaluate(val_dataloader, model, device, loss_function)

def evaluate(
        dataloader : torch.utils.data.DataLoader,
        model : nn.Module,
        device: torch.DeviceObjType,
        loss_function : nn.Module
    ):
    ''' runs evals on the given dataloader '''
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device=device, dtype=torch.float32).view(-1, 1)
            outputs = model(inputs)
            loss = loss_function(outputs, targets)
            val_loss += loss.item() * inputs.size(0)

        val_loss /= len(dataloader.dataset)
        print("Validation loss: ", val_loss)

def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Ensures all GPUs are seeded
    
    # Optional: Forces deterministic CUDA operations (may reduce training speed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def reward_from_probability(not_complaint_probability: float) -> int:
    """Map the model's P(not_complaint) output to the requested policy reward."""
    if not 0.0 <= not_complaint_probability <= 1.0:
        raise ValueError("not_complaint_probability must be between 0 and 1.")
    return 1 if not_complaint_probability >= 0.5 else -1


if __name__ == "__main__":
    set_global_seed(42)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = RewardFn().to(device)
    train_dl, val_dl, test_dl = load_dataset('datasets/reward_dataset.csv')

    # dataset stats
    _, y = train_dl.dataset.dataset.tensors
    y = y[train_dl.dataset.indices]
    print("Train stats: no. of 1's = ", len(y[y == 1]), " and 0's = ", len(y[y == 0]))
    _, y = val_dl.dataset.dataset.tensors
    y = y[val_dl.dataset.indices]
    print("Validation stats: no. of 1's = ", len(y[y == 1]), " and 0's = ", len(y[y == 0]))
    _, y = test_dl.dataset.dataset.tensors
    y = y[test_dl.dataset.indices]
    print("Test stats: no. of 1's = ", len(y[y == 1]), " and 0's = ", len(y[y == 0]))
    optimizer = optim.AdamW(model.parameters(), lr=5e-4)
    # optimizer = optim.SGD(model.parameters(), lr = 0.05)
    loss = torch.nn.BCELoss()

    train(n_epochs=200,
        train_dataloader=train_dl,
        val_dataloader=val_dl,
        model = model,
        device = device,
        optimizer=optimizer,
        loss_function=loss)

    model.eval()

    predictions = []
    actuals = []
    with torch.no_grad():
        for inputs, targets in test_dl:
            inputs, targets = inputs.to(device), targets.to(device)
            prob = model(inputs)
            if prob.item() >= 0.5:
                predictions += [1]
            else:
                predictions += [0]
            actuals.append(targets.item())

    print("Test metrics:\n==========")
    print(classification_report(actuals, predictions))
    print("\nConfusion matrix\n==============\n", confusion_matrix(actuals, predictions))
    torch.save(model.state_dict(), Path(__file__).resolve().parent / "value_function.pth")

    