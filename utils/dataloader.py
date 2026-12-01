import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

class DIV2KDataset(Dataset):
    def __init__(self, hr_dir, lr_dir, scale=8, lr_patch_size=None, is_train=True, repeat=4):
        super().__init__()
        self.scale = scale
        self.lr_patch_size = lr_patch_size if lr_patch_size else (192 // scale)
        self.is_train = is_train
        self.repeat = repeat if is_train else 1

        self.hr_paths = sorted([os.path.join(hr_dir, f) for f in os.listdir(hr_dir) if f.endswith('.png')])
        self.lr_paths = sorted([os.path.join(lr_dir, f) for f in os.listdir(lr_dir) if f.endswith('.png')])
        assert len(self.hr_paths) == len(self.lr_paths), "Number of HR and LR images must be the same."

        # Pre-load and mod-crop training images into RAM once
        self.cached_pairs = None
        if self.is_train:
            self.cached_pairs = []
            for lr_p, hr_p in zip(self.lr_paths, self.hr_paths):
                lr_img = cv2.cvtColor(cv2.imread(lr_p), cv2.COLOR_BGR2RGB)
                hr_img = cv2.cvtColor(cv2.imread(hr_p), cv2.COLOR_BGR2RGB)
                lr_img, hr_img = self._prepare_pair(lr_img, hr_img)
                self.cached_pairs.append((lr_img, hr_img))

    def _prepare_pair(self, lr_img, hr_img):
        # Further downscale x8 LR images when scale > 8
        if self.scale > 8:
            assert self.scale % 8 == 0, "Scale must be a multiple of 8 for x8 LR inputs."
            extra = self.scale // 8
            target_h = min(lr_img.shape[0], hr_img.shape[0] // 8) // extra
            target_w = min(lr_img.shape[1], hr_img.shape[1] // 8) // extra

            # Pre-crop x8 LR to exact multiple of extra to avoid half-pixel shift
            lr_img = lr_img[:target_h * extra, :target_w * extra]
            lr_t = torch.from_numpy(lr_img.transpose(2, 0, 1)).unsqueeze(0).float()
            lr_t = F.interpolate(
                lr_t, size=(target_h, target_w),
                mode='bicubic', align_corners=False, antialias=True
            ).clamp(0.0, 255.0).round()
            lr_img = lr_t.squeeze(0).permute(1, 2, 0).byte().numpy()

        lr_h, lr_w, _ = lr_img.shape
        hr_img = hr_img[:lr_h * self.scale, :lr_w * self.scale]
        return lr_img, hr_img

    def __len__(self):
        return len(self.hr_paths) * self.repeat

    def __getitem__(self, idx):
        base_idx = idx % len(self.hr_paths)
        if self.cached_pairs is not None:
            lr_image, hr_image = self.cached_pairs[base_idx]
        else:
            hr_image = cv2.cvtColor(cv2.imread(self.hr_paths[base_idx]), cv2.COLOR_BGR2RGB)
            lr_image = cv2.cvtColor(cv2.imread(self.lr_paths[base_idx]), cv2.COLOR_BGR2RGB)
            
            # Downscale and mod-crop HR to exact HR multiple if scale > 8
            lr_image, hr_image = self._prepare_pair(lr_image, hr_image)

        if self.is_train:
            # Random crop for training
            hr_h, hr_w, _ = hr_image.shape
            lr_h, lr_w, _ = lr_image.shape

            lr_patch_size = self.lr_patch_size
            hr_patch_size = lr_patch_size * self.scale

            # Randomly select the top-left corner for the LR patch
            # Capping max LR coords so not out of range when scaled up
            max_lr_x = min(lr_w, hr_w // self.scale) - lr_patch_size
            max_lr_y = min(lr_h, hr_h // self.scale) - lr_patch_size
            lr_x = random.randint(0, max_lr_x)
            lr_y = random.randint(0, max_lr_y)

            # Corresponding top-left corner for the HR patch
            hr_x = lr_x * self.scale
            hr_y = lr_y * self.scale
            hr_patch_size = self.lr_patch_size * self.scale

            lr_crop = lr_image[lr_y:lr_y + lr_patch_size, lr_x:lr_x + lr_patch_size]
            hr_crop = hr_image[hr_y:hr_y + hr_patch_size, hr_x:hr_x + hr_patch_size]

            # Augmentation
            lr_crop, hr_crop = self.augment(lr_crop, hr_crop)    

        else:
            # For validation/testing, we use the whole image
            lr_crop, hr_crop = lr_image, hr_image

        # Convert to tensor and normalize to [0, 1]
        lr_tensor = self.to_tensor(lr_crop)
        hr_tensor = self.to_tensor(hr_crop)
        
        return lr_tensor, hr_tensor

    def augment(self, lr, hr):
        # Random horizontal flip
        if random.random() > 0.5:
            lr = cv2.flip(lr, 1)
            hr = cv2.flip(hr, 1)

        # Random rotation (90 degrees)
        rot = random.randint(0, 3) 
        if rot > 0:
            lr = np.rot90(lr, k=rot)
            hr = np.rot90(hr, k=rot)

        return lr, hr

    def to_tensor(self, img):
        """Convert a numpy image (H, W, C) to a PyTorch tensor (C, H, W) and normalize to [0, 1]."""
        # Ensure contiguous array after potential numpy rotation
        img = np.ascontiguousarray(img)

        # Transpose axes from (H, W, C) to (C, H, W)
        tensor = torch.from_numpy(img.transpose((2, 0, 1))).float() / 255.0
        return tensor
