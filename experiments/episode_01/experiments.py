from torchvision import datasets
from torchvision import transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torchvision.utils as vutils


import torch
import torchvision

print("PyTorch Version:")
print(torch.__version__)

print("\nTorchVision Version:")
print(torchvision.__version__)

transform = transforms.ToTensor()

mnist_dataset = datasets.MNIST(
    root="./data/raw",
    train=True,
    download=True,
    transform=transform
)
print("Number of images:")
print(len(mnist_dataset))

image, label = mnist_dataset[0]

print(type(image))
print(image.shape)


plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Label: {label}")
plt.show()



dataloader = DataLoader(
    mnist_dataset,
    batch_size=64,
    shuffle=True
)

images, labels = next(iter(dataloader))

print(images.shape)
print(labels)
print(f"Min: {images.min()} Max: {images.max()}") #print(minimages.min())



images = images * 0.5 + 0.5
grid = vutils.make_grid(images, nrow=4)

plt.figure(figsize=(8, 8))
plt.imshow(grid.permute(1, 2, 0))
plt.title("MNIST Batch")
plt.axis("off")
plt.show()