
import torch
import torchvision


vgg16 = torchvision.models.vgg16(pretrained=False)
#保存方式1 模型结构+模型参数
#如果使用的是自己搭建的模型，那么方式一存在陷阱：需要讲整个模型复制到load文件中才可run，但不用再次实例化
# 以上问题可以通过 from vgg16_method1 import * 解决
torch.save(vgg16, "vgg16_method1.pth")
#保存方式2(保存成字典) 模型参数（官方推荐，相对来说数据量更小）
torch.save(vgg16.state_dict, "vgg16_method2.pth")