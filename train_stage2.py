import os
import sys
import argparse
from data import create_dataset
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from data.data_train_clip4 import AlignedDataset_all
from data.data_val_clip4 import AlignedDataset_val
from src.model_stage2 import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed)
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from train_val_split import create_train_valid_split
from torch.utils.data import ConcatDataset
import numpy as np
import torch

def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default='/scratch3/ven073/term2/sota_dataset/train')
    parser.add_argument("--dataroot2", type=str, default='/scratch3/ven073/term2/sota_dataset/val')
    parser.add_argument("--phase", type=str, default='train')
    parser.add_argument("--phase2", type=str, default='val')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=268, help='scale images to this size') #572,268
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='crop', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', action='store_true', help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--bsize", type=int, default=64)
    opt = parser.parse_args()
    return opt

sys.stdout.flush()
set_seed(10)


save_and_sample_every = 1000
if len(sys.argv) > 1:
    sampling_timesteps = int(sys.argv[1])
else:
    sampling_timesteps = 10


num_samples = 1
sum_scale = 0.01
image_size = 256
condition = True
opt = parsr_args()
sampling_timesteps = 10

milestone=500
results_folder = "/scratch3/ven073/term2/DiffUIR/finetune/diffuir_attntn"
pretrained_folder = "/scratch3/ven073/term2/DiffUIR/pretrained_weights/diffuir_all"
if condition:
    #if 'universal' in results_folder:
        dataset_haze = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='haze')
        dataset_resolution = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='resolution')
        dataset_rain = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='rain')
        dataset_noise = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='noise')
        dataset_blur = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='blur')
        dataset_mixed_train = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
        train_new_dataset=[dataset_haze, dataset_resolution, dataset_rain, dataset_noise, dataset_blur]
   


        dataset_haze_val = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='haze')
        dataset_resolution_val = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='resolution')
        dataset_rain_val = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='rain')
        dataset_noise_val = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='noise')
        dataset_blur_val = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='blur')
        dataset_mixed_val = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
        dataset_val=[dataset_haze_val, dataset_resolution_val, dataset_rain_val, dataset_noise_val, dataset_blur_val, dataset_mixed_val]
        
else:
     dataset_mixed = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
     new_dataset=dataset_mixed


torch.cuda.empty_cache()



def split_dataset_in_half(dataset):
    """
    Splits a given dataset into two random halves.
    Returns the first half.
    """
    # Calculate the lengths for the two halves
    half_length = int(len(dataset) * 0.5)
    remaining_length = len(dataset) - half_length
    
    # Use random_split to get two random subsets
    subset_1, _ = torch.utils.data.random_split(dataset, [half_length, remaining_length])
    
    return subset_1

# Apply the split function to each dataset in the lists
train_new_dataset = [split_dataset_in_half(d) for d in train_new_dataset]
train_new_dataset.append(dataset_mixed_train)

num_unet = 1
objective = 'pred_res'
test_res_or_noise = "res"
train_num_steps = 300000
train_batch_size =16
sum_scale = 0.01
delta_end = 1.8e-3

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

early_stopper = EarlyStopper(patience=5, min_delta=0.005)
model = UnetRes(
     dim=32,
     dim_mults=(1, 1, 1, 1),
     num_unet=num_unet,
     condition=condition,
     objective=objective,
     test_res_or_noise = test_res_or_noise
 )
diffusion = ResidualDiffusion(
    model,
    image_size=image_size,
    timesteps=1000,           # number of steps
    delta_end = delta_end,
    sampling_timesteps=sampling_timesteps,
    objective=objective,
    loss_type='l1',            # L1 or L2
    condition=condition,
    sum_scale=sum_scale,
    test_res_or_noise = test_res_or_noise,
   
)

    
torch.cuda.empty_cache()
writer = SummaryWriter('/scratch3/ven073/term2/DiffUIR/logs_atttn')

dataset_test=None

trainer = Trainer(
    diffusion,
    train_new_dataset,
    dataset_val,
    opt,
    train_batch_size=train_batch_size,
    num_samples=num_samples,
    train_lr=8e-5,
    train_num_steps=train_num_steps,         # total training steps
    gradient_accumulate_every=2,    # gradient accumulation steps
    ema_decay=0.995,                # exponential moving average decay
    amp=False,                        # turn on mixed precision
    convert_image_to="RGB",
    results_folder = results_folder,
    pretrained_folder=pretrained_folder,
    condition=condition,
    save_and_sample_every=save_and_sample_every,
    num_unet=num_unet, 
    writer=writer,
    early_stopper=early_stopper
    
)
trainer.load(milestone=500)

trainer.train()
