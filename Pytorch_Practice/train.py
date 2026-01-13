

from torch.nn import CrossEntropyLoss
from module import *
from torch.utils.data import DataLoader
import torchvision

# 准备数据集
train_data = torchvision.datasets.CIFAR10(r"./datasets", train=True, 
                                          transform=torchvision.transforms.ToTensor(), download=True )
test_data = torchvision.datasets.CIFAR10(r"./datasets", train=False, 
                                          transform=torchvision.transforms.ToTensor(), download=True )
# 数据集的长度
train_datasize = len(train_data)
test_datasize = len(test_data)
print("训练数据集的长度为:{}".format(train_datasize))
print("测试数据集的长度为:{}".format(test_datasize))
# 加载数据集
train_dataload = DataLoader(train_data, batch_size=64)
test_dataload = DataLoader(test_data, batch_size=64)
# 创建神经网络
pluto = Pluto()
# 构造损失函数
loss_fn = CrossEntropyLoss()
# 优化器 (1e-2=0.01)
learning_rate = 1e-2
optimizer = torch.optim.SGD(pluto.parameters(), lr=learning_rate)
# 开始训练
total_train_step = 0
total_test_step = 0
epoch = 10
for i in range(epoch):
    print("第{}轮训练开始".format(i+1))
    for data in train_dataload:
        imgs, targets = data
        output = pluto(imgs)
        loss = loss_fn(output, targets)

        #优化器
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_step = total_train_step + 1
        print("训练次数：{}, Loss:{}".format(total_train_step, loss.item()))
        

