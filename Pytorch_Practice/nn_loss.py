
import torch
from torch.nn import CrossEntropyLoss, L1Loss, MSELoss


inputs = torch.tensor([1, 2, 3], dtype=torch.float32)
targets = torch.tensor([1, 2, 5], dtype=torch.float32)

inputs = torch.reshape(inputs, (1, 1, 1, 3))
targets = torch.reshape(targets, (1, 1, 1, 3))

loss = L1Loss()
loss_mse = MSELoss()
output = loss(inputs, targets)
output_mse = loss_mse(inputs, targets)
print(output_mse)
print(output)

x = torch.tensor([0.1, 0.2, 0.3])
y = torch.tensor([1])
x = torch.reshape(x, (1, 3))
loss_cross = CrossEntropyLoss()
output_cross = loss_cross(x,y)
print(output_cross)
