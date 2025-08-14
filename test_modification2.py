import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import argparse
from data import create_dataset
from data.data_train_clip import AlignedDataset_all
from src.model_projection import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed)
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from train_val_split import create_train_valid_split
import numpy as np
import gc
import os
import torch


def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default='/scratch3/ven073/term2/term2_data/embed_data')
    parser.add_argument("--phase", type=str, default='test')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=256, help='scale images to this size') #568
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='none', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', type=bool, default=True, help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--bsize", type=int, default=4)
    opt = parser.parse_args()
    return opt

sys.stdout.flush()
set_seed(10)



save_and_sample_every = 1000
if len(sys.argv) > 1:
    sampling_timesteps = int(sys.argv[1])
else:
    sampling_timesteps = 10
train_num_steps = 505300

condition = True

train_batch_size = 1
num_samples = 1
image_size = 256


opt = parsr_args()

results_folder = "/scratch3/ven073/term2/DiffUIR/finetune/folder_projection"

test_data = AlignedDataset_all(opt, image_size, augment_flip=False, equalizeHist=True, crop_patch=False, generation=False, task='mixed')
torch.cuda.empty_cache()


num_unet = 1
objective = 'pred_res'
test_res_or_noise = "res"
sampling_timesteps = 10
sum_scale = 0.001
ddim_sampling_eta = 0.
delta_end = 1.8e-3



model = UnetRes(
     dim=32,
     dim_mults=(1, 1, 1, 1),
     num_unet=num_unet,
     condition=condition,
     objective=objective,
     test_res_or_noise = test_res_or_noise,
     embedding_dim=512,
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

    

writer = None
stopper=None
train_dataset=None
val_dataset=None



trainer = Trainer(
    diffusion,
    dataset_train=train_dataset,
    dataset_val=val_dataset,
    dataset_test=test_data,
    opts=opt,
    train_batch_size=train_batch_size,
    num_samples=num_samples,
    train_lr=4e-5,
    train_num_steps=train_num_steps,         # total training steps
    gradient_accumulate_every=4,    # gradient accumulation steps
    ema_decay=0.995,                # exponential moving average decay
    amp=False,                        # turn on mixed precision
    convert_image_to="RGB",
    results_folder = results_folder,
    condition=condition,
    save_and_sample_every=save_and_sample_every,
    num_unet=num_unet,writer=writer,
    early_stopper=stopper)

gc.collect()
# test


print("Testing started------------>")
trainer.load_for_testing(7700)
trainer.set_results_folder('./result')
trainer.test(last=True)
