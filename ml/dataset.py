from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from .transforms import get_transforms


def load_dataset(dataset_path, transform):
    return ImageFolder(root=dataset_path, transform=transform)


def get_dataloaders(dataset_path="prepared"):
    dataset_path = Path(dataset_path)

    transform = get_transforms()
    # Prepara los conjuntos de entrenamiento y validación.
    training = load_dataset(dataset_path / "train", transform)
    validation = load_dataset(dataset_path / "validation", transform)

    # Comprueba que ambos conjuntos tengan las mismas etiquetas.
    if training.class_to_idx != validation.class_to_idx:
        raise ValueError("Train y validation deben tener las mismas clases.")

    # Organiza las imágenes en lotes de 32.
    training_loader = DataLoader(training, batch_size=32, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=32, shuffle=False)

    return training_loader, validation_loader