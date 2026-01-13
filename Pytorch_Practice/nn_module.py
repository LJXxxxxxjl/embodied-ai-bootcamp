import torch
from torch import nn

class Pluto(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        output = input + 1
        return output
    
pluto = Pluto()
input = torch.tensor(1.0)
output = pluto(input)
print(output)


