import torch
from torch import nn
from torch.nn import ReLU, Sigmoid
import torchvision
from torch.utils.data import DataLoader 
from torch.utils.tensorboard import SummaryWriter
dataset = torchvision.datasets.CIFAR10(r"./dataset", train= False, transform=torchvision.transforms.ToTensor(), download=False)
dataloader = DataLoader(dataset, batch_size=64)
writer= SummaryWriter("logs_relu")

input = torch.tensor([[1, -0.5],
                      [-1, 3]])
input = torch.reshape(input, [-1, 1, 2, 2])
print(input)

class Pluto(nn.Module):
    def __init__(self):
        super(Pluto, self).__init__()
        self.relu = ReLU()
        self.sigmoid = Sigmoid()
    def forward(self, input):
        output = self.sigmoid(input)
        return output
pluto = Pluto()
# output = pluto(input)
step = 0
for data in dataloader:
    imgs, targets= data
    writer.add_images("input", imgs, step)
    output = pluto(imgs)
    writer.add_images("output", output, step)
    step = step +1
writer.close()

print(output)

    