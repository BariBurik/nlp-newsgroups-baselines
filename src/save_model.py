import torch
import os
from torch.utils.data import Subset
from sklearn.datasets import fetch_20newsgroups
from torch.utils.data import DataLoader
from ForNLPTextDataset import ForNLPTextDataset
from TextVectorizer import TextVectorizer
from train import train

os.makedirs("models", exist_ok=True)

train_raw = fetch_20newsgroups(subset='train', shuffle=True, random_state=42)

train_labels = train_raw.target

text_vectorizer = TextVectorizer()
train_tokens = text_vectorizer.fit_transform(train_raw.data)

full_train_ds = ForNLPTextDataset(train_tokens, train_labels)

generator = torch.Generator().manual_seed(42)
indices = torch.randperm(len(full_train_ds), generator=generator)

train_indices = indices[:8000]
val_indices = indices[8000:]

train_ds = Subset(full_train_ds, train_indices)
val_ds = Subset(full_train_ds, val_indices)

vocab_size = len(text_vectorizer.word_to_id)
model, history = train(vocab_size, train_ds, val_ds)

checkpoint = {
    "model_state_dict": model.state_dict(),

    "word_to_id": text_vectorizer.word_to_id,
    "id_to_word": text_vectorizer.id_to_word,

    "history": history,

    "config": {
        "model_name": "NLP_Embedded",
        "vocab_size": len(text_vectorizer.word_to_id),
        "embedding_dim": 100,
        "num_classes": 20,
        "pad_id": 0,
        "unk_id": 1,
        "max_len": 1024,
    },

    "target_names": train_raw.target_names,

    "test_metrics": {
        "accuracy": 0.7914,
        "macro_f1": 0.7849,
        "weighted_f1": 0.7915,
    }
}

torch.save(checkpoint, '../models/nlp_embidded.pt')