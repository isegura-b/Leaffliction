import os
import sys
import shutil
import argparse
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt

AUGMENTED = "augmented_directory"
EFFECTS = ["Flip", "Rotate", "Skew", "Shear", "Crop", "Distortion"]


def augment(image, effect):
    height, width = image.shape[:2]

    if effect == "Flip":
        return cv2.flip(image, 1)

    if effect == "Rotate":
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

    if effect == "Skew":
        points1 = np.float32([
            [0, 0], [width, 0],
            [0, height], [width, height]
        ])
        points2 = np.float32([
            [width * 0.2, 0], [width, 0],
            [0, height], [width * 0.8, height]
        ])
        matrix = cv2.getPerspectiveTransform(points1, points2)
        return cv2.warpPerspective(image, matrix, (width, height))

    if effect == "Shear":
        matrix = np.float32([[1, 0.2, 0], [0, 1, 0]])
        return cv2.warpAffine(image, matrix, (width, height))

    if effect == "Crop":
        crop = image[
            height // 10:height * 9 // 10,
            width // 10:width * 9 // 10
        ]
        return cv2.resize(crop, (width, height))

    if effect == "Distortion":
        map_x, map_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32)
        )
        map_x = map_x + 5 * np.sin(map_y / 10)
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)


def augment_all(image):
    return {effect: augment(image, effect) for effect in EFFECTS}


def display(results):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for axis, (effect, result) in zip(axes.flat, results.items()):
        axis.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        axis.set_title(effect)
        axis.axis("off")

    plt.tight_layout()
    plt.show()


def augment_image(path):
    image = cv2.imread(path)

    if image is None:
        print("Image not found")
        sys.exit(1)

    name, extension = os.path.splitext(os.path.basename(path))
    results = augment_all(image)

    for effect, result in results.items():
        cv2.imwrite(name + "_" + effect + extension, result)

    display(results)


def plant_of(path):
    return os.path.basename(path).split("_")[0].lower()


def find_classes(directory):
    classes = {}

    for current, _, files in os.walk(directory):
        images = [
            os.path.join(current, file)
            for file in files
            if file.lower().endswith(".jpg")
        ]

        if images:
            classes[current] = images

    return classes


def add_images(path, images, count):
    for i in range(count):
        image_path = random.choice(images)
        effect = EFFECTS[i % len(EFFECTS)]
        result = augment(cv2.imread(image_path), effect)

        name = os.path.splitext(os.path.basename(image_path))[0]
        filename = name + "_" + effect + "_" + str(i + 1) + ".jpg"
        cv2.imwrite(os.path.join(path, filename), result)


def balance_dataset(directory, destination):
    if os.path.abspath(directory) != os.path.abspath(destination):
        shutil.copytree(directory, destination, dirs_exist_ok=True)

    classes = find_classes(destination)

    if not classes:
        print("No images found")
        sys.exit(1)

    targets = {}

    for path, images in classes.items():
        plant = plant_of(path)
        targets[plant] = max(targets.get(plant, 0), len(images))

    print()

    for path, images in classes.items():
        missing = targets[plant_of(path)] - len(images)
        add_images(path, images, missing)

        print(
            os.path.basename(path), ":",
            len(images), "originals +",
            missing, "new =",
            targets[plant_of(path)]
        )

    print("\nBalanced dataset saved in", destination)

    display(augment_all(cv2.imread(next(iter(classes.values()))[0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="image, or directory to balance")
    parser.add_argument(
        "-d", "--dest", default=AUGMENTED,
        help="directory where the balanced dataset is saved "
             "(default: " + AUGMENTED + "; same as path to balance in place)"
    )
    args = parser.parse_args()

    if os.path.isdir(args.path):
        balance_dataset(args.path, args.dest)
    elif os.path.isfile(args.path):
        augment_image(args.path)
    else:
        print("Path not found:", args.path)
        sys.exit(1)
