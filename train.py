import torch
from torch import nn

from mnist_model import MNISTCNN, get_dataloaders


def train_one_epoch(model, loader, criterion, optimizer, device):
    # Włączenie trybu treningowego
    model.train()

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        # Przeniesienie danych na CPU lub GPU
        images = images.to(device)
        labels = labels.to(device)

        # Wyzerowanie gradientów
        optimizer.zero_grad()

        # Predykcja i obliczenie straty
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Propagacja wsteczna i aktualizacja wag
        loss.backward()
        optimizer.step()

        # Sumowanie straty z uwzględnieniem rozmiaru batcha
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    # Średnia strata dla całego zbioru treningowego
    return total_loss / total_samples


def evaluate(model, loader, device):
    # Włączenie trybu ewaluacji
    model.eval()

    correct = 0
    total = 0

    # Wyłączenie obliczania gradientów
    with torch.no_grad():
        for images, labels in loader:
            # Przeniesienie danych na CPU lub GPU
            images = images.to(device)
            labels = labels.to(device)

            # Predykcja klas cyfr
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            # Zliczanie poprawnych odpowiedzi
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    # Dokładność klasyfikacji w procentach
    accuracy = 100.0 * correct / total

    return accuracy


def main():
    # Wybór urządzenia
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    # Pobranie danych MNIST
    train_loader, test_loader = get_dataloaders(batch_size=64)

    # Utworzenie modelu CNN
    model = MNISTCNN().to(device)

    # Funkcja straty i optymalizator
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Trenowanie przez 3 epoki
    epochs = 3

    for epoch in range(epochs):
        average_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        print(f"Epoch {epoch + 1}/{epochs} | Loss: {average_loss:.4f}")

    # Ewaluacja na zbiorze testowym
    accuracy = evaluate(model, test_loader, device)
    print(f"Test accuracy: {accuracy:.2f}%")

    # Zapis wytrenowanych wag
    torch.save(model.state_dict(), "mnist_model.pth")
    print("Model saved: mnist_model.pth")


if __name__ == "__main__":
    main()
