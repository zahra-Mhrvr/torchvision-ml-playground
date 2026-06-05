import matplotlib.pyplot as plt
import torchvision

def show_images(images):
    img_grid = torchvision.utils.make_grid(images)
    plt.imshow(img_grid.permute(1, 2, 0))
    plt.axis("off")
    plt.show()

    from src.utils.visualization import show_images

show_images(images[:8])

