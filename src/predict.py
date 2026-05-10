import torch


def predict(model, xb):
    logits = model(xb)
    preds = torch.argmax(logits, dim=1)

    return logits, preds