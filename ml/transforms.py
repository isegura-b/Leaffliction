from torchvision import transforms


def to_rgb(image):
    return image.convert("RGB")


def get_transforms():
    return transforms.Compose([

        transforms.Lambda(to_rgb),
        transforms.Resize((224, 224)),
        # Convierte la imagen en un tensor de 3 x 224 x 224.
        # Pasa los valores de los píxeles de [0, 255] a [0, 1].
        transforms.ToTensor(),
        transforms.Normalize( mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])