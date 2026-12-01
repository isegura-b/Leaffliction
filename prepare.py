# Divide las imágenes originales en train (80%) y validation (20%).

import argparse
from pathlib import Path
from random import Random
from shutil import copy2
from torchvision.datasets.folder import IMG_EXTENSIONS


def prepare_dataset(source="leaves/images", destination="prepared"):
    source = Path(source).resolve()
    destination = Path(destination).resolve()

    if not source.is_dir():
        raise ValueError("El origen no existe.")
    if destination.exists():
        raise ValueError("El destino ya existe.")
    if source in destination.parents:
        raise ValueError("El destino no puede estar dentro del origen.")

    random = Random(42)
    classes = {}

    # Buscar las imágenes de cada clase.
    for folder in sorted(source.rglob("*")):
        if not folder.is_dir():
            continue

        images = []
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                images.append(p)

        if not images:
            continue

        images.sort()
        if folder.name in classes:
            raise ValueError("Nombre de clase repetido.")

        # Mezclar y dividir las imágenes.
        random.shuffle(images)
        split = round(len(images) * 0.8)

        if split == 0 or split == len(images):
            raise ValueError("No hay suficientes imágenes.")

        training = images[:split]
        validation = images[split:]

        classes[folder.name] = (training, validation)

    if not classes:
        raise ValueError("No se encontraron imágenes.")

    # Copiar las imágenes.
    for name in classes:
        training, validation = classes[name]

        train_folder = destination / "train" / name
        val_folder = destination / "validation" / name

        train_folder.mkdir(parents=True)
        val_folder.mkdir(parents=True)

        for image in training:
            copy2(image, train_folder / image.name)

        for image in validation:
            copy2(image, val_folder / image.name)

        print(f"{name}: train={len(training)}, validation={len(validation)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("source", nargs="?", default="leaves/images")
    parser.add_argument("destination", nargs="?", default="prepared")

    args = parser.parse_args()
    prepare_dataset(args.source, args.destination)