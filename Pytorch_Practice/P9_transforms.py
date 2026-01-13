from PIL import Image
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
img_path = r"data\train\ants_image\0013035.jpg"
img = Image.open(img_path)
writer = SummaryWriter("logs")
tensor_trans = transforms.ToTensor()
tensor_img = tensor_trans(img)
print(img)
print(tensor_img)
writer.add_image("Transform", tensor_img, 1)
writer.close()


