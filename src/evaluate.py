import torch
from torch.utils.data import DataLoader
from predict import predict
from collate_fn import collate_fn


def count_metrics(tp, fp, fn):
    if fp + tp == 0:
        precision = 0
    else:
        precision = tp / (fp + tp)
    if fn + tp == 0:
        recall = 0
    else:
        recall = tp / (fn + tp)
    if precision + recall == 0:
        f1 = 0
    else:
        f1 = (2 * recall * precision) / (precision + recall)

    return f1


def evaluate(ds, model, bs=64):
    model.eval()
    with torch.no_grad():
        dl = DataLoader(ds, batch_size=bs, collate_fn=collate_fn)
        accuracy = 0
        macro_f1 = 0
        weight_f1 = 0
        weight_support = 0
        all_preds = []
        all_labels = []
        for text_ids, labels in dl:
            _, preds = predict(model, text_ids)
            all_preds.append(preds)
            all_labels.append(labels)
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        true = (all_preds == all_labels).sum().item()
        accuracy = true / len(all_labels)

        for c in range(20):
            tp = ((all_preds == c) & (all_labels == c)).sum().item()
            fn = ((all_preds != c) & (all_labels == c)).sum().item()
            fp = ((all_preds == c) & (all_labels != c)).sum().item()

            f1 = count_metrics(tp, fp, fn)
            support = tp + fn

            macro_f1 += f1
            weight_f1 += f1 * support
            weight_support += support

        macro_f1 /= 20
        weight_f1 /= weight_support

        return accuracy, macro_f1, weight_f1