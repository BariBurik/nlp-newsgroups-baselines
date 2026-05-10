import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torch import nn
from evaluate import evaluate
from predict import predict
from get_model import TextModel
from sklearn.datasets import fetch_20newsgroups
from torch.utils.data import DataLoader
from ForNLPTextDataset import ForNLPTextDataset
from TextVectorizer import TextVectorizer
from collate_fn import collate_fn
from plot_stats.plot_history import plot_loss_history, plot_val_f1_history
from plot_stats.plot_confusion_matrix import plot_confusion_matrix
from plot_stats.results_table import print_results_table
from matplotlib import pyplot as plt

checkpoint = torch.load("../models/nlp_embidded.pt")
history = checkpoint["history"]
vocab_size = checkpoint['config']["vocab_size"]
word_to_id = checkpoint["word_to_id"]
id_to_word = checkpoint["id_to_word"]

test_raw = fetch_20newsgroups(subset='test', random_state=42)

test_labels = test_raw.target

text_vectorizer = TextVectorizer(id_to_word=id_to_word, word_to_id=word_to_id)
test_tokens = text_vectorizer.transform(test_raw.data)

test_ds = ForNLPTextDataset(test_tokens, test_labels)

model = TextModel(vocab_size)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

accuracy, macro_f1, weight_f1 = evaluate(test_ds, model)

test_dl = DataLoader(test_ds, batch_size=64, collate_fn=collate_fn)
all_pred = []
all_label = []
for xb, yb in test_dl:
    _, pred = predict(model, xb)
    all_pred.append(pred)
    all_label.append(yb)
all_pred = torch.cat(all_pred)
all_label = torch.cat(all_label)

target_names = test_raw.target_names

plot_loss_history(history, save_path="../plots/loss_curve.png")
plot_val_f1_history(history, save_path="../plots/val_f1_curve.png")

plot_confusion_matrix(
    all_label,
    all_pred,
    target_names,
    save_path="../plots/confusion_matrix.png"
)

plt.show()

results = [
    {
        "Model": "CountVectorizer + LogisticRegression",
        "Accuracy": 0.789,
        "Macro F1": 0.782,
        "Weighted F1": 0.788,
    },
    {
        "Model": "TF-IDF + LogisticRegression",
        "Accuracy": 0.828,
        "Macro F1": 0.820,
        "Weighted F1": 0.826,
    },
    {
        "Model": "Embedding + Mean Pooling + Linear",
        "Accuracy": 0.791,
        "Macro F1": 0.785,
        "Weighted F1": 0.791,
    },
]

print_results_table(results)