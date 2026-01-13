from sympy import true
from torch import nn
import torch
from torch.utils.data import DataLoader
import torchvision
from torch.nn import Linear





dataset = torchvision.datasets.CIFAR10(r"./dataset", train=False, transform=torchvision.transforms.ToTensor(), download=False )
cifar_loader = DataLoader(dataset, batch_size=64, drop_last=True)


class Pluto(nn.Module):
    def __init__(self):
        super(Pluto, self).__init__()
        self.linear1 = Linear(196608, 10)
    
    def forward(self, input):
        output = self.linear1(input)
        return output
pluto = Pluto()
step = 0
for data in cifar_loader:
    imgs, targets = data
    output = torch.flatten(imgs)
    output = pluto(output)
    print(output.shape)



