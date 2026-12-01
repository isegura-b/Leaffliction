
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import torch

from ml.dataset import get_dataloaders
from ml.model import create_model
from ml.trainer import train_model
from prepare import prepare_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    # Comprobar las opciones de entrenamiento.
    if args.epochs < 1:
        parser.error("El número de épocas debe ser mayor que cero.")

    # Dividir en una copia temporal si recibimos originales.
    with TemporaryDirectory() as temporary:
        directory = args.directory
        if not ((directory / "train").is_dir()
                and (directory / "validation").is_dir()):
            if (directory / "train").exists() or (directory / "validation").exists():
                parser.error("Faltan train/ o validation/.")
            directory = Path(temporary) / "prepared"
            try:
                prepare_dataset(args.directory, directory)
            except (OSError, ValueError) as error:
                parser.error(f"No se pueden preparar las imágenes: {error}")

        train(directory, args.epochs, parser)


def train(directory, epochs, parser):
    effects = ("Flip", "Rotate", "Skew", "Shear", "Crop", "Distortion")
    augmented_images = []

    for image in (directory / "train").rglob("*"):
        if not image.is_file():
            continue
        if image.suffix.lower() != ".jpg":
            continue
        for effect in effects:
            if f"_{effect}" in image.stem:
                augmented_images.append(image)
                break

    # Cargar imágenes.
    try:
        train_loader, validation_loader = get_dataloaders(directory)
    except (FileNotFoundError, ValueError) as error:
        parser.error(f"No se pueden cargar las imágenes: {error}")

    classes = train_loader.dataset.classes
    if len(classes) < 2:
        parser.error("Se necesitan al menos dos clases de enfermedades.")

    # Crear y entrenar la CNN.
    model = create_model(len(classes))
    model = train_model(model, train_loader, validation_loader, epochs=epochs)

    # Guardar los pesos aprendidos y los nombres de las enfermedades.
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes
    }, "model.pth")

    print("Modelo guardado en model.pth")

    with ZipFile("Leaffliction.zip", "w", ZIP_DEFLATED) as archive:
        archive.write("model.pth")
        for image in augmented_images:
            archive.write(image, image.relative_to(directory))

    print("Modelo e imágenes aumentadas guardados en Leaffliction.zip")


if __name__ == "__main__":
    main()
