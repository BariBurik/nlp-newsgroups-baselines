import os
import matplotlib.pyplot as plt
import torch


def create_confusion_matrix(labels, preds, num_classes=20, bs=64):
    confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int32)

    for true_label, pred_label in zip(labels, preds):
        confusion_matrix[true_label.long(), pred_label.long()] += 1

    return confusion_matrix


def plot_confusion_matrix(labels, preds, target_names, save_path=None):
    confusion_matrix = create_confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(10, 10))

    im = ax.imshow(confusion_matrix)

    class_names = [target_names[i] for i in range(len(target_names))]

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))

    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    fig.colorbar(im, ax=ax)

    for i in range(confusion_matrix.shape[0]):
        for j in range(confusion_matrix.shape[1]):
            value = int(confusion_matrix[i, j])
            ax.text(j, i, value, ha="center", va="center")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig