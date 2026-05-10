import os
import matplotlib.pyplot as plt


def plot_loss_history(history, save_path=None):
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]

    epochs = range(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(epochs, train_loss, label="Train loss")
    ax.plot(epochs, val_loss, label="Validation loss")

    ax.set_title("Train and validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()

    fig.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_val_f1_history(history, save_path=None):
    val_f1 = history["val_f1"]
    epochs = range(1, len(val_f1) + 1)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(epochs, val_f1, label="Validation weighted F1")

    if "best_epoch" in history:
        best_epoch = history["best_epoch"] + 1
        ax.axvline(best_epoch, linestyle="--", label=f"Best epoch: {best_epoch}")

    ax.set_title("Validation F1 per epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1")
    ax.legend()

    fig.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig