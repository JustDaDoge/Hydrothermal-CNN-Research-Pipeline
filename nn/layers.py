import torch
import torch.nn as nn
import torchvision.models as models

class value_classifier(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()

        #define resnet model
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        #freezing CNN layers so they don't get messed up during training
        for param in self.resnet.parameters():
            param.requires_grad = False

        # layers 3 & 4 are specific to cats, dogs, etc, not satilete imagery. Need to enable gradients
        #for param in self.resnet.layer4.parameters():
            #param.requires_grad=True

        #for param in self.resnet.layer3.parameters():
            #param.requires_grad=True

        #disabling the final classifier
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

        self.classify = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
    def forward(self, inSAR_image):
        #resnet
        x = self.resnet(inSAR_image)

        y = self.classify(x)

        return y
