import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import sys
import argparse
from data import create_dataset
from data.universal_dataset import AlignedDataset_all
from src.model_withloader import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed)
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from train_val_split import create_train_valid_split
import numpy as np

def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default='/scratch3/ven073/term2/term2_data')
    parser.add_argument("--phase", type=str, default='train')
    parser.add_argument("--phase2", type=str, default='val')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=268, help='scale images to this size') #572,268
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='crop', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', action='store_true', help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--bsize", type=int, default=128)
    opt = parser.parse_args()
    return opt

sys.stdout.flush()
set_seed(10)

save_and_sample_every = 1000
if len(sys.argv) > 1:
    sampling_timesteps = int(sys.argv[1])
else:
    sampling_timesteps = 10

train_batch_size = 128
num_samples = 1
sum_scale = 0.01
image_size = 256
condition = True
opt = parsr_args()
sampling_timesteps = 10

milestone=500
results_folder = "/scratch3/ven073/term2/DiffUIR/finetune/diffuir_all"
pretrained_folder = "/scratch3/ven073/term2/DiffUIR/pretrained_weights/diffuir_all"
if condition:
    #if 'universal' in results_folder:
        dataset_haze = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='haze')
        dataset_resolution = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='resolution')
        dataset_rain = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='rain')
        dataset_noise = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='noise')
        dataset_blur = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='blur')
        dataset_mixed_train = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
        train_new_dataset=[dataset_haze, dataset_resolution, dataset_rain, dataset_noise, dataset_blur, dataset_mixed_train]

        len_fog = len(dataset_haze)
        len_light = len(dataset_resolution)
        len_rain = len(dataset_rain)
        len_snow = len(dataset_noise)
        len_blur = len(dataset_blur)
        len_mixed = len(dataset_mixed_train)
        dataset_sizes = np.array([len_fog, len_light, len_rain, len_snow, len_blur])
        total_size = dataset_sizes.sum()
       

        
       
    #else:
        #dataset_mixed_train = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
        #dataset_mixed_val = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
        #new_dataset=[dataset_mixed_train, dataset_mixed_val]
else:
     dataset_mixed = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
     new_dataset=dataset_mixed



#train_new_dataset,val_new_dataset = create_train_valid_split(condition,opt,image_size)
      
num_unet = 1
objective = 'pred_res'
test_res_or_noise = "res"
train_num_steps = 574900
train_batch_size = 128
sum_scale = 0.01
delta_end = 1.8e-3


#model = UnetRes(
#    dim=64,
#    dim_mults=(1, 2, 4, 8),
 #   num_unet=num_unet,
#    condition=condition,
#    objective=objective,
 #   test_res_or_noise = test_res_or_noise

#)

class EarlyStopper:
    def __init__(self, patience=3, min_delta=0):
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
early_stopper = EarlyStopper(patience=3, min_delta=10)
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

    

writer = SummaryWriter('/scratch3/ven073/term2/DiffUIR/logsall')


val_new_dataset=None

trainer = Trainer(
    diffusion,
    train_new_dataset,
    total_size,
    opt,
    train_batch_size=train_batch_size,
    num_samples=num_samples,
    train_lr=4e-5,
    train_num_steps=train_num_steps,         # total training steps
    gradient_accumulate_every=4,    # gradient accumulation steps
    ema_decay=0.995,                # exponential moving average decay
    amp=False,                        # turn on mixed precision
    convert_image_to="RGB",
    results_folder = results_folder,
    pretrained_folder=pretrained_folder,
    milestone=milestone,
    condition=condition,
    save_and_sample_every=save_and_sample_every,
    num_unet=num_unet, writer=writer,
    early_stopper=early_stopper
    
)

# train

trainer.train()
