import torch.nn as nn

from torchvision import models
from torchvision.models import ResNet18_Weights

#Loading a Pretrained ResNet18 Model
model = models.resnet18(
    weights=ResNet18_Weights.DEFAULT
)
# Freezing the Feature Extractor 
for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features

#replace the output layer
model.fc = nn.Linear(
    num_features,
    10
)

# Unfreeze the output layer
for param in model.fc.parameters():
    param.requires_grad = True

#This model is now ready for training.