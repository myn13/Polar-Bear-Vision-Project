'''
Original code that we modified to insert into src/core/extract_large_embeddings.py
Source: "Model Usage / Image Embeddings" example on the MegaDescriptor-L-384 model card
https://huggingface.co/BVRA/MegaDescriptor-L-384  (license: CC BY-NC 4.0)
Paper: Čermák et al., "WildlifeDatasets: An open-source toolkit for animal re-identification", WACV 2024.
Copied unchanged. Our adapted version is load_large_extractor in src/core/extract_large_embeddings.py.
'''

import timm
import torch
import torchvision.transforms as T

from PIL import Image
from urllib.request import urlopen

model = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True)
model = model.eval()

train_transforms = T.Compose([T.Resize(size=(384, 384)),
                              T.ToTensor(), 
                              T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]) 

img = Image.open(urlopen(
    'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
))

output = model(train_transforms(img).unsqueeze(0))  # output is (batch_size, num_features) shaped tensor
# output is a (1, num_features) shaped tensor
