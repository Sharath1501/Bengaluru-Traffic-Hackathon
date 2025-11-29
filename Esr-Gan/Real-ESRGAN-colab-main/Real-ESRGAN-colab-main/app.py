import torch
from PIL import Image
import numpy as np
from realesrgan import RealESRGAN
import warnings

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if device.type == 'cpu':
    warnings.warn("CUDA is not available. Using CPU instead.")

model = RealESRGAN(device, scale=4)
model.load_weights('weights/RealESRGAN_x4.pth')

path_to_image = 'inputs/3570.jpg'
image = Image.open(path_to_image).convert('RGB')

sr_image = model.predict(image)

sr_image.save('results/3570.jpg')
