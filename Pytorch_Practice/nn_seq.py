
from torch import nn
import torch
from torch.nn import Conv2d, Flatten, Linear, MaxPool2d, Sequential
from torch.utils.tensorboard.writer import SummaryWriter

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
input = torch.ones((64, 3, 32, 32))
output = pluto(input)
print(output.shape)

writer = SummaryWriter("logs_seq")
writer.add_graph(pluto, input)
writer.close()