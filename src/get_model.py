import torch
from torch import nn


class TextModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, num_classes=20, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.emb = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id
        )
        self.lin = nn.Linear(embedding_dim, num_classes)

    def masked_mean_pooling(self, embeddings, input_ids):
        mask = (input_ids != self.pad_id)
        mask = mask.unsqueeze(-1)

        masked_embeddings = embeddings * mask

        summed = masked_embeddings.sum(dim=1)

        lengths = mask.sum(dim=1)
        lengths = lengths.clamp(min=1)

        pooled = summed / lengths

        return pooled

    def forward(self, xb):
        embeddings = self.emb(xb)
        pooled = self.masked_mean_pooling(embeddings, xb)
        logits = self.lin(pooled)
        return logits


def get_model(vocab_size, embedding_dim=100, num_classes=20, pad_id=0, lr=0.001, betas=(0.9, 0.999), eps=1/10**8):
    model = TextModel(vocab_size, embedding_dim, num_classes, pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=eps)
    return model, optimizer