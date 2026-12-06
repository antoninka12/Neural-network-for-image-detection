"""Osobny skrypt pomocniczy do eksperymentów i wykresów."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from mnist_model import MNISTCNN, get_dataloaders
from cifar10_model import CIFAR10CNN, get_cifar10_datasets
from train import train_one_epoch, evaluate


# Ustawienia eksperymentu
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001
SEED = 42
CONFIGS = [(8, 16), (16, 32), (32, 64)]
BASELINE = (16, 32)
# Można zmienić na ("MNIST",) lub ("MNIST", "CIFAR-10").
FILTER_DATASETS = ("CIFAR-10",)
RESULTS = Path("results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(name, filters):
    if name == "MNIST":
        model = MNISTCNN()
        channels, size = 1, 7
    else:
        model = CIFAR10CNN()
        channels, size = 3, 8

    # Bazowy model pozostaje identyczny z oryginałem.
    if filters != BASELINE:
        c1, c2 = filters
        model.conv1 = nn.Conv2d(channels, c1, 3, padding=1)
        model.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        model.fc1 = nn.Linear(c2 * size * size, 64)

    return model.to(DEVICE)


def run(name, train_data, filters):
    torch.manual_seed(SEED)

    # Każda konfiguracja używa tego samego podziału danych na danym zbiorze.
    n_val = len(train_data) // 10
    train, val = random_split(
        train_data, [len(train_data) - n_val, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    train_loader = DataLoader(
        train, batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )
    val_loader = DataLoader(val, batch_size=BATCH_SIZE)
    model = make_model(name, filters)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    history = []
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )
        accuracy = evaluate(model, val_loader, DEVICE)
        history.append({
            "dataset": name, "conv1": filters[0], "conv2": filters[1],
            "parameters": count, "epoch": epoch,
            "train_loss": loss, "validation_accuracy": accuracy
        })
        print(f"{name} | {filters} | epoka {epoch}/{EPOCHS} | "
              f"loss {loss:.4f} | val accuracy {accuracy:.2f}%", flush=True)

    return model, history


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(histories):
    # Przebieg uczenia bazowych modeli na obu zbiorach.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in ("MNIST", "CIFAR-10"):
        h = histories[(name, BASELINE)]
        epochs = [r["epoch"] for r in h]
        axes[0].plot(epochs, [r["validation_accuracy"] for r in h],
                     marker="o", label=name)
        axes[1].plot(epochs, [r["train_loss"] for r in h],
                     marker="o", label=name)
    axes[0].set_title("Accuracy w kolejnych epokach")
    axes[0].set_ylabel("Validation accuracy [%]")
    axes[1].set_title("Loss w kolejnych epokach")
    axes[1].set_ylabel("Training loss")
    for ax in axes:
        ax.set_xlabel("Epoka")
        ax.set_xticks(range(1, EPOCHS + 1))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "epoki.png", dpi=200)
    plt.close(fig)

    # Słupki porównujące końcową accuracy dla różnych liczb filtrów.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [f"{a}/{b}" for a, b in CONFIGS]
    width = 0.75 / len(FILTER_DATASETS)
    for i, name in enumerate(FILTER_DATASETS):
        values = [histories[(name, c)][-1]["validation_accuracy"] for c in CONFIGS]
        x = [j + (i - (len(FILTER_DATASETS) - 1) / 2) * width
             for j in range(len(CONFIGS))]
        bars = ax.bar(x, values, width=width, label=name)
        ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_xticks(range(len(CONFIGS)), labels)
    ax.set_xlabel("Liczba filtrów Conv1 / Conv2")
    ax.set_ylabel("Validation accuracy [%]")
    ax.set_title(f"Wpływ liczby filtrów po {EPOCHS} epokach")
    ax.set_ylim(0, 108)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "filtry.png", dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    print(f"Urządzenie: {DEVICE}", flush=True)
    mnist_train, mnist_test = get_dataloaders(BATCH_SIZE)
    cifar_train, cifar_test = get_cifar10_datasets()
    data = {
        "MNIST": (mnist_train.dataset, mnist_test.dataset),
        "CIFAR-10": (cifar_train, cifar_test)
    }
    histories = {}
    rows, tests = [], []

    for name, (train_data, test_data) in data.items():
        configs = CONFIGS if name in FILTER_DATASETS else [BASELINE]
        for filters in configs:
            model, history = run(name, train_data, filters)
            histories[(name, filters)] = history
            rows.extend(history)
            if filters == BASELINE:
                # Zbiór testowy służy do końcowej oceny bazowego modelu,
                # a nie do wyboru konfiguracji filtrów.
                accuracy = evaluate(
                    model, DataLoader(test_data, batch_size=BATCH_SIZE), DEVICE
                )
                tests.append({"dataset": name, "test_accuracy": accuracy})
                print(f"{name} | test accuracy: {accuracy:.2f}%", flush=True)

    save_csv(RESULTS / "wyniki.csv", rows)
    save_csv(RESULTS / "test_accuracy.csv", tests)
    plot_results(histories)
    print("Gotowe! Wykresy i wyniki zapisane w folderze results.")


if __name__ == "__main__":
    main()
