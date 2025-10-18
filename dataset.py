import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as tv_trans


class RoofDataset(Dataset):

    def __init__(self, image_dir, label_dir, transform=None):

        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform

        # Get those images that DO have labels
        self.images = sorted(os.listdir(label_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_path = os.path.join(self.image_dir, self.images[idx])
        label_path = os.path.join(self.label_dir, self.images[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(label_path).convert("L")

        image = image.resize((256, 256))
        mask = mask.resize((256, 256))

        if self.transform:
            image = self.transform(image)
        else:
            image = tv_trans.ToTensor()(image)

        mask = np.array(mask)
        mask = (mask > 128).astype(np.float32)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask



