from src.data.transforms import (
    train_transforms,
    val_transforms
)
from src.data.dataloader import (
    train_loader,
    test_loader
)
from src.models.resnet import model

#print(train_transforms)
#print()
#print(val_transforms)



def main():

    images, labels = next(iter(train_loader))

    #print(images.shape)
    #print(labels.shape)

    images, labels = next(iter(test_loader))

    #print(images.shape)
    #print(labels.shape)

"""
print(len(train_data))
print(len(test_data))
print(train_data.classes)
print(train_data.class_to_idx)
image, label = train_data[0]

print(image.shape)
print(label)
"""
print(model.fc)
if __name__ == "__main__":
    main()