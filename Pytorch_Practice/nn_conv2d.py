import torch
import torchvision
from torch.utils.data import DataLoader
from torch import nn
from torch.nn import Conv2d
from torch.utils.tensorboard import SummaryWriter
test_data = torchvision.datasets.CIFAR10(r"./dataset", train=False, transform=torchvision.transforms.ToTensor(),download=True)
test_loader = DataLoader(test_data, batch_size=64)

class Pluto(nn.Module):
    def __init__(self):
        super().__init__()
        self.con1 = Conv2d(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0)

    def forward(self, x):
        x = self.con1(x)
        return x
writer = SummaryWriter("logs")
pluto = Pluto()
step = 0
for data in test_loader:
    imgs, target = data
    output = pluto(imgs)
    writer.add_images("input", imgs, step)

    output = torch.reshape(output, (-1, 3, 30, 30))
    writer.add_images("output", output, step)
    step = step + 1
writer.close()



