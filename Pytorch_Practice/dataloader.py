import  torchvision 
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

#准备测试集
test_data = torchvision.datasets.CIFAR10(r"./dataset", train=False, transform=torchvision.transforms.ToTensor())

#获取数据集中第一个数据 droplast=false是指最后有余数
test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=True, num_workers=0, drop_last=False)
# img, target = test_data[0]
# print(img.shape)
# print(target)
step = 0
writer = SummaryWriter("dataloader")
for data in test_loader:
    imgs, targets = data
    writer.add_images("test_data", imgs, step )
    step = step + 1
writer.close()    

