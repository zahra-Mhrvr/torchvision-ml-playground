from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import matplotlib.pyplot as plt

# --------------------------------------------------
# Step 1: Create a transform
# --------------------------------------------------

transform = transforms.Compose([
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ToTensor()
])

# --------------------------------------------------
# Step 2: Load the CIFAR-10 dataset
# --------------------------------------------------

cifar10_dataset = datasets.CIFAR10(
    root="./data/raw",
    train=True,
    download=True,
    transform=transform
)

# --------------------------------------------------
# Step 3: Print dataset size
# --------------------------------------------------

print("Dataset size:")
print(len(cifar10_dataset))

# --------------------------------------------------
# Step 4: Create a DataLoader
# --------------------------------------------------

dataloader = DataLoader(
    cifar10_dataset,
    batch_size=16,
    shuffle=True
)

# --------------------------------------------------
# Step 5: Get the first batch
# --------------------------------------------------

images, labels = next(iter(dataloader))

# --------------------------------------------------
# Step 6: Print batch information
# --------------------------------------------------

print("\nBatch tensor shape:")
print(images.shape)

print("\nFirst 16 labels:")
print(labels.tolist())

# --------------------------------------------------
# Step 7: Visualize the images
# --------------------------------------------------
#images = images * 0.5 + 0.5
grid = vutils.make_grid(
    images,
    nrow=4
)

plt.figure(figsize=(8, 8))
plt.imshow(grid.permute(1, 2, 0))
plt.title("CIFAR-10 Batch (4x4 Grid)")
plt.axis("off")
plt.show()