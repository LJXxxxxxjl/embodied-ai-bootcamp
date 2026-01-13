
import torch
from torch import nn
import torchvision


vgg16_true = torchvision.models.vgg16(pretrained=True)
vgg16_false = torchvision.models.vgg16(pretrained=False)

vgg16_true.classifier.add_module("add_linear", nn.Linear(in_features=1000, out_features=10))
print(vgg16_true)
vgg16_false.classifier[6] = nn.Linear(in_features=4096, out_features=10)
print(vgg16_false)