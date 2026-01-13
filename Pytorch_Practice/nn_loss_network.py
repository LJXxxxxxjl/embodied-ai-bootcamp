
from torch import nn
import torch
from torch.nn import Conv2d, CrossEntropyLoss, Flatten, Linear, MaxPool2d, Sequential
from torch.utils.data import DataLoader
import torchvision

dataset = torchvision.datasets.CIFAR10(r"./dataset", train= False, transform=torchvision.transforms.ToTensor(), download=False)
dataloader = DataLoader(dataset, batch_size=1)

class Pluto(nn.Module):
    def __init__(self):
        super(Pluto, self).__init__()
        self.model1 = Sequential(
            Conv2d(in_channels=3, out_channels=32, kernel_size=5, padding=2 ),
            MaxPool2d(2),
            Conv2d(in_channels=32, out_channels=32, kernel_size=5, padding=2 ),
            MaxPool2d(2),
            Conv2d(in_channels=32, out_channels=64, kernel_size=5, padding=2 ),
            MaxPool2d(2),
            Flatten(),
            Linear(in_features=1024, out_features=64),
            Linear(in_features=64, out_features=10)
        )
    def forward(self, x):
        x = self.model1(x)
        return x
pluto = Pluto()
loss_cross = CrossEntropyLoss()
optim = torch.optim.SGD(pluto.parameters(), lr=0.01)
epoch = 0
for epoch in range(20):
    running_loss = 0.0
    for data in dataloader:
        imgs, targets= data
        output = pluto(imgs)
        loss = loss_cross(output, targets)
        optim.zero_grad()
        loss.backward()
        optim.step()
        running_loss = running_loss + loss
    print(running_loss)

   