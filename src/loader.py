import os
import random 
import time
ALLSTART = time.time()

from torch.utils.data import Dataset
from torchvision.io import read_image
import torch
from torchvision import transforms
from pytorch_wavelets import DWTForward, DWTInverse

from train_params import train_identity_file, train_emotion_file, s1_video_clip_dir, s2_video_clip_dir, s3_video_clip_dir, test_identity_file, test_emotion_file, num_frames, image_size

# class WaveletTransform:
#     def __init__(self, wave='db1', level=1):
#         self.dwt = DWTForward(J=level, wave=wave)
#         self.idwt = DWTInverse(wave=wave)

#     def __call__(self, x):
#         if x.ndimension() == 3:
#             x = x.unsqueeze(0)
#         low, high = self.dwt(x)
#         return low, high


class Cremad(Dataset):
    def __init__(self, mode, stage):
        assert mode in ['train', 'validation', 'infer_train']
        assert stage in [1,2,3]
        self.mode=mode
        if stage == 1:
            self.clip_dir = s1_video_clip_dir
        elif stage == 2:
            self.clip_dir = s2_video_clip_dir
        else:
            self.clip_dir = s3_video_clip_dir
        self.num_frames = num_frames
        self.image_size = image_size
        if self.mode == 'train':
            self.identity_file = train_identity_file
            self.emotion_file = train_emotion_file
            self.transform = transforms.Compose([
                transforms.ConvertImageDtype(torch.float),  # float \in [0, 1]
                transforms.Resize((self.image_size, self.image_size)),                 
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # normalize
                transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
            ])

        if self.mode == 'infer_train':
            self.identity_file = train_identity_file
            self.emotion_file = train_emotion_file
            self.transform = transforms.Compose([
                transforms.ConvertImageDtype(torch.float),  # float \in [0, 1]
                transforms.Resize((self.image_size, self.image_size)),                 
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # normalize
            ])
            
        if self.mode == 'validation':
            self.identity_file = test_identity_file
            self.emotion_file = test_emotion_file
            self.transform = transforms.Compose([
                transforms.ConvertImageDtype(torch.float),  # float \in [0, 1]
                transforms.Resize((self.image_size, self.image_size)),                 
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # normalize
            ])


        self.data = self.prepare_data()


    def sample_frames(self, frames: list):
        assert type(frames) == list
        total_frames = len(frames)
        if total_frames == self.num_frames:
            return frames
        elif total_frames < self.num_frames:
            # repeat the last frame, add the last frame until the number of frames is 16
            return frames + [frames[-1]] * (self.num_frames - total_frames)
        else:
            return frames[::total_frames//self.num_frames][:self.num_frames]  

    def read_csv(self, file_path):
        data = {}
        with open(file_path, 'r') as f:
            # igore the header
            f.readline()
            # from the second line
            lines = f.readlines()
            for line in lines:
                clip_name, label = line.strip().split(',')
                while len(clip_name) < 5:
                    clip_name = '0' + clip_name
                data[clip_name] = label
        return data

    def prepare_data(self):
        """
        data: list of ([clip_path, clip_path, ... x16], [identity_label, emotion_label])
        
        """
        data=[]
        dir_identity = self.read_csv(self.identity_file)
        dir_emotion = self.read_csv(self.emotion_file)
        for clip_name in dir_identity.keys():
            clip_path = os.path.join(self.clip_dir, clip_name)
            if not os.path.exists(clip_path):
                continue
            frames = sorted(os.listdir(clip_path))
            if len(frames) == 0:
                continue
            frames = [os.path.join(clip_path, f) for f in frames]
            frames = self.sample_frames(frames)
            data.append((frames, [int(dir_identity[clip_name]), int(dir_emotion[clip_name])]))
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        frames, labels = self.data[idx]
        images = []
        for frame in frames:
            image = read_image(frame)
            if self.transform:
                image = self.transform(image)
            images.append(image)
        images = torch.stack(images, dim=0)
        return images, torch.tensor(labels, dtype=torch.long)
