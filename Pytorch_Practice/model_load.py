
import torch
import torchvision

# 方式一
model = torch.load(r"vgg16_method1.pth")
# print(model)

# 方式二  需要重新加载模型
vgg16 = torchvision.models.vgg16(pretrained=False)
vgg16.load_state_dict(torch.load(r"vgg16_method2.pth"))
