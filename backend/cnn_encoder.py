import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # remove the fully connected layer
        modules = list(resnet.children())[:-2]
        self.features = nn.Sequential(*modules)

    def forward(self, x):
        return self.features(x)
