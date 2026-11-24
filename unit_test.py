import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mnist_model import MNISTCNN
from train import train_one_epoch, evaluate



import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mnist_model import MNISTCNN
from train import train_one_epoch, evaluate

DEVICE = torch.device("cpu")


# ==========================================
# TESTY MNIST_MODEL.PY
# ==========================================

# Test 1 - tworzenie modelu
def test_model_creation():
    model = MNISTCNN()
    assert isinstance(model, nn.Module)


# Test 2 - poprawność wymiarów wyjściowych
def test_output_shape():
    model = MNISTCNN()
    model.eval()

    images = torch.randn(4, 1, 28, 28)

    with torch.no_grad():
        output = model(images)

    assert output.shape == (4, 10)


# Test 3 - poprawność wartości wyjściowych
def test_output_finite():
    model = MNISTCNN()
    model.eval()

    images = torch.randn(4, 1, 28, 28)

    with torch.no_grad():
        output = model(images)

    assert torch.isfinite(output).all()


# ==========================================
# TESTY TRAIN.PY
# ==========================================

# Przygotowanie danych testowych
@pytest.fixture
def training_data():
    torch.manual_seed(42)

    model = nn.Linear(2, 2)

    images = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    labels = torch.tensor([0, 1])

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=2
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1
    )

    return model, loader, criterion, optimizer


# Test 4 - poprawność obliczania straty
def test_train_loss(training_data):
    model, loader, criterion, _ = training_data

    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.0
    )

    images, labels = loader.dataset.tensors

    with torch.no_grad():
        expected_loss = criterion(
            model(images), labels
        ).item()

    loss = train_one_epoch(
        model, loader, criterion, optimizer, DEVICE
    )

    assert loss == pytest.approx(expected_loss)


# Test 5 - aktualizacja wag
def test_weights_update(training_data):
    model, loader, criterion, optimizer = training_data

    old_weights = model.weight.detach().clone()

    train_one_epoch(
        model, loader, criterion, optimizer, DEVICE
    )

    assert not torch.equal(old_weights, model.weight)


# Przygotowanie danych do ewaluacji
def create_eval_loader(labels):
    images = torch.tensor([
        [5.0, 1.0],
        [1.0, 5.0]
    ])

    return DataLoader(
        TensorDataset(images, torch.tensor(labels)),
        batch_size=2
    )


# Test 6 - wszystkie odpowiedzi poprawne
def test_evaluate_correct():
    model = nn.Identity()
    loader = create_eval_loader([0, 1])

    accuracy = evaluate(model, loader, DEVICE)

    assert accuracy == 100.0


# Test 7 - wszystkie odpowiedzi błędne
def test_evaluate_incorrect():
    model = nn.Identity()
    loader = create_eval_loader([1, 0])

    accuracy = evaluate(model, loader, DEVICE)

    assert accuracy == 0.0


# Test 8 - połowa odpowiedzi poprawna
def test_evaluate_partial():
    model = nn.Identity()
    loader = create_eval_loader([0, 0])

    accuracy = evaluate(model, loader, DEVICE)

    assert accuracy == 50.0
