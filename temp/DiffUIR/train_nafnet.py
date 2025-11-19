import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import argparse
from data import create_dataset
from data.data_train_llava2 import AlignedDataset_all
from data.data_val_llava2 import AlignedDataset_val
from src.model_nafnet import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed)
import warnings
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), 'NAFNet'))
warnings.filterwarnings("ignore", category=FutureWarning)
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), 'NAFNet'))

def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default='/scratch3/ven073/term1_inputs/datanew')
    parser.add_argument("--dataroot2", type=str, default='/scratch3/ven073/term1_inputs/datanew/valfolder')
    parser.add_argument("--phase", type=str, default='train')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=268, help='scale images to this size') #572,268
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='crop', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', action='store_true', help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--bsize", type=int, default=2)
    opt = parser.parse_args()
    return opt

sys.stdout.flush()
set_seed(10)

save_and_sample_every = 1000
if len(sys.argv) > 1:
    sampling_timesteps = int(sys.argv[1])
else:
    sampling_timesteps = 20


num_samples = 1
sum_scale = 0.01
image_size = 256
condition = True
opt = parsr_args()

results_folder = "/scratch3/ven073/term2/DiffUIR/finetune/diffuir_nafnet"


dataset_haze = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='haze')
dataset_light = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='resolution')
dataset_rain = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='rain')
dataset_noise = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='noise')
dataset_blur = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='blur')
dataset_mixed= AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
dataset = [dataset_light,dataset_haze,dataset_rain, dataset_noise, dataset_blur,dataset_mixed]
dataset_hazeval = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='haze')
dataset_lightval = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='resolution')
dataset_rainval = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='rain')
dataset_noiseval = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='noise')
dataset_blurval = AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='blur')
dataset_mixedval= AlignedDataset_val(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task='mixed')
dataset_val = [dataset_lightval,dataset_hazeval,dataset_rainval, dataset_noiseval, dataset_blurval,dataset_mixedval]
    
num_unet = 1
objective = 'pred_res'
test_res_or_noise = "res"
train_num_steps = 300000
train_batch_size = 21
sum_scale = 0.01
delta_end = 1.8e-3

model = UnetRes(
    dim=64,
    dim_mults=(1, 2, 4, 8),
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

trainer = Trainer(
    diffusion,
    dataset,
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
    condition=condition,
    save_and_sample_every=save_and_sample_every,
    num_unet=num_unet,
)

# train
trainer.load(130)
trainer.train()
