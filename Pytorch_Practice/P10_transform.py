#transforms的使用方法：1. 多看官方文档 2. 关注输入输出 3. 关注所需要的参数

from PIL import Image
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("logs")
img_path = r"images\0013035.jpg"
img = Image.open(img_path)

# Totensor
trans_totensor = transforms.ToTensor()
tensor_img = trans_totensor(img)
writer.add_image("Totensor", tensor_img,1)
# Normalize
trans_norms = transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
norms_img = trans_norms(tensor_img)
writer.add_image("Norms", norms_img, 2)

# Resize
trans_resize = transforms.Resize([50,50])
resize_img = trans_resize(img)
resize_img = trans_totensor(resize_img)
writer.add_image("Resize", resize_img, 3)

#Compose
trans_resize_2 = transforms.Resize(100)
trans_compose = transforms.Compose([trans_resize_2, trans_totensor])
compose_img = trans_compose(img)
writer.add_image("Compose", compose_img, 4)

writer.close()
