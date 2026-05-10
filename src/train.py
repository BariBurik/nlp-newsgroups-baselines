from get_model import get_model
import torch
from torch.utils.data import DataLoader
from torch import nn
from collate_fn import collate_fn
from evaluate import evaluate
from copy import deepcopy

loss_func = nn.CrossEntropyLoss()


def train(vocab_size, train_ds, val_ds, epochs=20, lr=0.001, bs=64):
    model, opt = get_model(vocab_size)
    train_dl = DataLoader(train_ds, shuffle=True, collate_fn=collate_fn, batch_size=bs)
    val_dl = DataLoader(val_ds, collate_fn=collate_fn, batch_size=bs)
    train_losses_history = []
    val_losses_history = []
    val_f1_history = []
    best_epoch = 0
    best_loss_avg = float('inf')
    best_f1 = 0
    best_model_state = deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        train_sum_of_losses = 0
        for train_text_ids, train_labels in train_dl:
            train_logit = model(train_text_ids)
            train_loss = loss_func(train_logit, train_labels)
            train_sum_of_losses += train_loss.item()
            opt.zero_grad()
            train_loss.backward()
            opt.step()
        train_loss_avg = train_sum_of_losses / len(train_dl)
        train_losses_history.append(train_loss_avg)
        model.eval()
        with torch.no_grad():
            val_sum_of_losses = 0
            for val_text_ids, val_labels in val_dl:
                val_logit = model(val_text_ids)
                val_loss = loss_func(val_logit, val_labels)
                val_sum_of_losses += val_loss.item()
            val_loss_avg = val_sum_of_losses / len(val_dl)
            val_losses_history.append(val_loss_avg)
            _, _, f1 = evaluate(val_ds, model)
            val_f1_history.append(f1)
            if f1 > best_f1:
                best_f1 = f1
                best_epoch = epoch
                best_loss_avg = val_loss_avg
                best_model_state = deepcopy(model.state_dict())
            elif abs(f1 - best_f1) < 1e-3 and val_loss_avg < best_loss_avg:
                best_epoch = epoch
                best_loss_avg = val_loss_avg
                best_model_state = deepcopy(model.state_dict())
    model.load_state_dict(best_model_state)
    history = {
        "train_loss": train_losses_history,
        "val_loss": val_losses_history,
        "val_f1": val_f1_history,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "best_val_loss": best_loss_avg
    }

    return model, history