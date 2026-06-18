import torch

from PIL import Image

from src.models.resnet import model
from src.data.transforms import (
    val_transforms
)

classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


def predict_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    image = val_transforms(image)

    image = image.unsqueeze(0)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    return (
        classes[predicted.item()],
        confidence.item()
    )

prediction, confidence = predict_image(
    "test_image.jpg"
)

print(
    f"Prediction: {prediction}"
)

print(
    f"Confidence: {confidence:.2%}"
)