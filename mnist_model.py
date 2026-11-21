from pathlib import Path
from urllib.request import urlretrieve
from torch.utils.data import TensorDataset, DataLoader
import gzip
import struct
import torch
from torch import nn

class DownloadMNIST:
    def __init__(self):
        self.mnist_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

    def download_data(self, filename):
        full_data_url = self.mnist_url + filename
        file_path = self.data_dir / filename

        if not file_path.exists():
            urlretrieve(full_data_url, file_path)
            print("Plik pobrany!")
        else:
            print("Plik już istnieje!")

    def unpack_file(self, filename):
        file_path = self.data_dir / filename
        output_path = file_path.with_suffix("")  # Usuwa .gz

        if not output_path.exists():
            with gzip.open(file_path, "rb") as source:
                with open(output_path, "wb") as destination:
                    destination.write(source.read())

    def load_images(self, filename):
        file_path = self.data_dir / filename

        with open(file_path, "rb") as file:
            # MAGIC 4 | L.OBRAZÓW 4 | WIERSZE 4 | KOLUMNY 4 
            magic, count, rows, cols = struct.unpack(
                ">IIII", 
                file.read(16)
                )

            pixels = file.read() # Reszta ramki

        images = torch.tensor(list(pixels), dtype=torch.float32)/ 255.0 #Zmiena na tensor
        images = images.reshape(count, 1, rows, cols) #Zmienia sposób ułożenia ich w tensorze

        return images

    def load_labels(self, filename):
        file_path = self.data_dir / filename

        with open(file_path, "rb") as file:
            magic, count = struct.unpack(
                ">II", 
                file.read(8)
                )

            labels = file.read()
        
        labels = torch.tensor(list(labels), dtype=torch.int64)

        return labels





def get_dataloaders(batch_size=64):
    data = DownloadMNIST()

    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
    ]

    for file in files:
        data.download_data(file)
        data.unpack_file(file)

    # TRENING
    train_imag = data.load_images("train-images-idx3-ubyte")
    train_label = data.load_labels("train-labels-idx1-ubyte")

    # TESTY
    test_imag = data.load_images("t10k-images-idx3-ubyte")
    test_label = data.load_labels("t10k-labels-idx1-ubyte")

    # Łączenie obrazów z etykietami
    train_dataset = TensorDataset(train_imag, train_label)
    test_dataset = TensorDataset(test_imag, test_label)

    # Tworzenie paczek danych
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__() #Konstruktory klasy nn

        #WARSTAWA WYKRYWANIA CECH OBRAZU
        self.conv1 = nn.Conv2d(
            in_channels = 1, #U nas jeden kanał bo 1x28x28
            out_channels=16, #Ile filtrów najbardziej normalna wartość to 16
            kernel_size=3, # Każdy z filtrów jes 3x3 czyli 16 filtrów 3x3 kratki
            padding=1 #Żeby obraz się nie zmiejszył dodajemy padding
            )

        #DRUGI OBIEG
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        #WARSTWA RELU
        self.relu = nn.ReLU() #zeruje ujemne wagi 

        #WARSTWA ZMNIEJSZAJĄCA ROZMAIR MAP CECH
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(
            in_features=32 * 7 * 7,
            out_features=64
        )

        self.fc2 = nn.Linear(
            in_features=64,
            out_features=10
        )
                
    def forward(self, x):
        # PIERWSZY BLOK KONWOLUCYJNY
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # DRUGI BLOK KONWOLUCYJNY
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        # SPŁASZCZANIE MAP CECH
        x = self.flatten(x)

        # WARSTWY W PEŁNI POŁĄCZONE
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x

def main():
    model = MNISTCNN()

    test_x = torch.randn(64, 1, 28, 28)
    wynik = model(test_x)

    print(wynik.shape)


if __name__ == "__main__":
    # Pobieramy dane MNIST
    train_loader, test_loader = get_dataloaders()

    # Pobieramy jeden batch prawdziwych obrazów
    images, labels = next(iter(test_loader))

    # Tworzymy naszą sieć
    model = MNISTCNN()

    # Przepuszczamy obrazy przez sieć
    outputs = model(images)

    # Sprawdzamy wymiary
    print("Obrazy:", images.shape)
    print("Etykiety:", labels.shape)
    print("Wyniki sieci:", outputs.shape)

    # Sprawdzamy pierwszą prawdziwą cyfrę
    print("Prawdziwa cyfra:", labels[0].item())
    print("Cyfra wskazana przez sieć:", outputs[0].argmax().item())