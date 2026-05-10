import torch


def collate_fn(batch):
    max_len = 0
    for xb, _ in batch:
        max_len = max(max_len, len(xb))

    padded_texts = []
    labels = []

    for text_ids, label in batch:
        padded_txt = text_ids + [0] * (max_len - len(text_ids))
        padded_texts.append(padded_txt)
        labels.append(label)

    padded_texts = torch.tensor(padded_texts, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)

    return padded_texts, labels