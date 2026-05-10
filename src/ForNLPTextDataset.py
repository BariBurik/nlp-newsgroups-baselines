import os
from torch.utils.data import Dataset


class ForNLPTextDataset(Dataset):
    def __init__(self, X, Y):
        if len(X) != len(Y):
            raise ValueError("X and Y must have the same length")

        self.labels = Y
        self.input_ids = X

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        text = self.input_ids[idx]
        label = self.labels[idx]
        return text, label
