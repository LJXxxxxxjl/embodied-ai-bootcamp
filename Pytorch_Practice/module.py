
from torch import nn
import torch
from torch.nn import Flatten, Linear

# 神经网络的搭建
class Pluto(nn.Module):
    def __init__(self):
        super(Pluto, self).__init__()
        self.model=nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2 ),
            nn.MaxPool2d(2),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=5, stride=1, padding=2 ),
            nn.MaxPool2d(2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2 ),
            nn.MaxPool2d(2),
            Flatten(),
            Linear(in_features=1024, out_features=64),
            Linear(in_features=64, out_features=10),
        )
    def forward(self, x):
        y = self.model(x)
        return y
# 检验网络正确性
if __name__ == '__main__':
    pluto=Pluto()
    imput = torch.ones((64, 3, 32, 32))
    output = pluto(imput)
    print(output.shape)