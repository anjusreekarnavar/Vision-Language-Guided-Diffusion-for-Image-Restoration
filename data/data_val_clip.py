import os
from data.base_dataset import BaseDataset, get_params, get_transform
from data.image_folder import make_embed_dataset,make_dataset, make_dataset_all, make_dataset_all_text, make_dataset_3, make_dataset_5, make_dataset_6, make_dataset_4, make_dataset_2
from PIL import Image
from pathlib import Path
import numpy as np
import random
import torchvision.transforms.functional as TF
import torchvision.transforms as transforms
import Augmentor
import cv2
import torch





class AlignedDataset_val(BaseDataset):
    """A dataset class for paired image dataset.

    It assumes that the directory '/path/to/data/train' contains image pairs in the form of {A,B}.
    During test time, you need to prepare a directory '/path/to/data/test'.
    """

    def __init__(self, opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False, task=None):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        self.equalizeHist = equalizeHist
        self.augment_flip = augment_flip
        self.crop_patch = crop_patch
        self.generation = generation
        self.image_size = image_size
        self.opt = opt
     
        
        if opt.phase == 'train':
            self.dir_Aresl = os.path.join(opt.dataroot2, 'resolution/' + opt.phase + '/input')
            self.dir_Bresl = os.path.join(opt.dataroot2, 'resolution/' + opt.phase + '/target')
            self.dir_resembed=os.path.join('/scratch3/ven073/term2/term2_data/llava_description/val', 'resolution/input')
            self.dir_Anoise = os.path.join(opt.dataroot2, 'noise/' + opt.phase + '/input')
            self.dir_Bnoise = os.path.join(opt.dataroot2, 'noise/' + opt.phase  + '/target')
            self.dirnoiembed=os.path.join('/scratch3/ven073/term2/term2_data/llava_description/val', 'noise/input')
            self.dir_Ablur = os.path.join(opt.dataroot2, 'blur/' + opt.phase + '/input')
            self.dir_Bblur = os.path.join(opt.dataroot2, 'blur/' + opt.phase + '/target')
            self.dir_bluembed=os.path.join('/scratch3/ven073/term2/term2_data/llava_description/val', 'blur/input')
            self.dir_Arain = os.path.join(opt.dataroot2, 'rain/' + opt.phase + '/input')
            self.dir_Brain =  os.path.join(opt.dataroot2,'rain/'+ opt.phase + '/target')
            self.dir_rainembed=os.path.join('/scratch3/ven073/term2/term2_data/llava_description/val','rain/input')
            self.dir_Ahaze=os.path.join(opt.dataroot2,'haze/' + opt.phase + '/target')
            self.dir_Bhaze=os.path.join(opt.dataroot2,'haze/'+ opt.phase + '/input')
            self.dir_hazembed=os.path.join('/scratch3/ven073/term2/term2_data/llava_description/val','haze/input')
            self.dir_Amixed=os.path.join(opt.dataroot2,'mixed/' + opt.phase + '/input')
            self.dir_Bmixed=os.path.join(opt.dataroot2,'mixed/' + opt.phase + '/target')
            self.dir_mixembed=os.path.join('/scratch3/ven073/term2/term2_data/llava_description/val','mixed/input')
            
        else:
            self.dir_A=os.path.join(opt.dataroot2,'random/' + opt.phase + '/input')
            self.dir_B=os.path.join(opt.dataroot2,'random/'+ opt.phase+ '/target')
            self.dir_embed = os.path.join(opt.dataroot2, 'random/' + opt.phase + '/random_embed')
        #test
        if opt.phase == 'train':
            if task == 'light':
                if opt.phase == 'train':
                    self.A_paths = sorted(make_dataset_2(self.dir_Alol, self.dir_Alsrw, opt.max_dataset_size))
                    self.B_paths = sorted(make_dataset_2(self.dir_Blol, self.dir_Blsrw, opt.max_dataset_size))
                else:
                    self.A_paths = sorted(make_dataset(self.dir_Alol, opt.max_dataset_size))
                    self.B_paths = sorted(make_dataset(self.dir_Blol, opt.max_dataset_size))
            elif task == 'rain':
              
                self.A_paths = sorted(make_dataset(self.dir_Arain, opt.max_dataset_size))
                self.B_paths = sorted(make_dataset(self.dir_Brain, opt.max_dataset_size))
                self.A_embed = make_embed_dataset(self.dir_rainembed, self.A_paths, opt.max_dataset_size)

            elif task == 'resolution':
               
                self.A_paths = sorted(make_dataset(self.dir_Aresl, opt.max_dataset_size))
                self.B_paths = sorted(make_dataset(self.dir_Bresl, opt.max_dataset_size))
                self.A_embed=sorted(make_embed_dataset(self.dir_resembed,self.A_paths,opt.max_dataset_size))
            elif task == 'haze':
               
                self.A_paths = sorted(make_dataset(self.dir_Ahaze, opt.max_dataset_size))
                self.B_paths = sorted(make_dataset(self.dir_Bhaze, opt.max_dataset_size))
                self.A_embed=sorted(make_embed_dataset(self.dir_hazembed,self.A_paths,opt.max_dataset_size))
            elif task == 'blur':
                
                self.A_paths = sorted(make_dataset(self.dir_Ablur, opt.max_dataset_size))
                self.B_paths = sorted(make_dataset(self.dir_Bblur, opt.max_dataset_size))
                self.A_embed=sorted(make_embed_dataset(self.dir_bluembed,self.A_paths,opt.max_dataset_size))
            elif task == 'noise':
              
                self.A_paths = sorted(make_dataset(self.dir_Anoise, opt.max_dataset_size))
                self.B_paths = sorted(make_dataset(self.dir_Bnoise, opt.max_dataset_size))
                self.A_embed=sorted(make_embed_dataset(self.dirnoiembed,self.A_paths,opt.max_dataset_size))
            elif task == 'mixed':
               
                self.A_paths = sorted(make_dataset(self.dir_Amixed, opt.max_dataset_size))
                self.B_paths = sorted(make_dataset(self.dir_Bmixed, opt.max_dataset_size))
                self.A_embed=sorted(make_embed_dataset(self.dir_mixembed,self.A_paths,opt.max_dataset_size))
      
        else:
            self.A_paths = sorted(make_dataset(self.dir_A, opt.max_dataset_size))
            self.B_paths = sorted(make_dataset(self.dir_B, opt.max_dataset_size))
            self.A_embed=sorted(make_embed_dataset(self.dir_embed,self.A_paths,opt.max_dataset_size))
        
        self.A_size = len(self.A_paths)  # get the size of dataset A
        print('input_data size',self.A_size)
        self.B_size = len(self.B_paths)  # get the size of dataset B
        print('Groundtruth size',self.B_size)
        assert(self.opt.load_size >= self.opt.crop_size)   # crop_size should be smaller than the size of loaded image
        assert len(self.A_paths) == len(self.A_embed) # lenth of images and embeddings should be equal
        print('embedding size',len(self.A_embed))
        if len(self.A_paths) == 0 or len(self.B_paths) == 0 or len(self.A_embed) == 0:
            raise ValueError("Dataset contains zero files. Check your paths or data.")

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index - - a random integer for data indexing

        Returns a dictionary that contains A, B, A_paths and B_paths
            A (tensor) - - an image in the input domain
            B (tensor) - - its corresponding image in the target domain
            A_paths (str) - - image paths
            B_paths (str) - - image paths (same as A_paths)
        """
        # read a image given a random integer index
        
        A_path = self.A_paths[index % self.A_size]  # make sure index is within then range
        B_path = self.B_paths[index % self.B_size]
        embed_path = self.A_embed[index % self.A_size]

        condition = Image.open(A_path).convert('RGB') #condition
        gt = Image.open(B_path).convert('RGB') #gt
        embed = torch.load(embed_path) #embeddings
       
        
        if 'LOL' in A_path or 'LSRW' in A_path:
            condition = cv2.cvtColor(np.asarray(condition), cv2.COLOR_RGB2BGR)
            gt = cv2.cvtColor(np.asarray(gt), cv2.COLOR_RGB2BGR)
        
            if self.crop_patch:
                gt, condition = self.get_patch([gt, condition], self.image_size)
            if 'LOL' in A_path:
                condition = self.cv2equalizeHist(condition) if self.equalizeHist else condition
            else:
                condition = condition

            images = [[gt, condition]]
            p = Augmentor.DataPipeline(images)
            if self.augment_flip:
                p.flip_left_right(1)
            g = p.generator(batch_size=1)
            augmented_images = next(g)
            gt = cv2.cvtColor(augmented_images[0][0], cv2.COLOR_BGR2RGB)
            condition = cv2.cvtColor(augmented_images[0][1], cv2.COLOR_BGR2RGB)
        
            gt = self.to_tensor(gt)
            condition = self.to_tensor(condition)
        else:
            w, h = condition.size
            wg,hg=gt.size
            transform_params = get_params(self.opt, condition.size)
            A_transform = get_transform(self.opt, transform_params, grayscale=False)
            B_transform = get_transform(self.opt, transform_params, grayscale=False)
            condition = A_transform(condition)
            gt = B_transform(gt)
            
            if self.opt.phase == 'train':
                osize = [256, 256]
                resi = transforms.Resize(osize, transforms.InterpolationMode.BICUBIC)
                if h < 256 or w < 256:
                    condition = resi(condition)
                if hg < 256 or wg < 256:
                    gt = resi(gt)
            else:
                osize = [256, 256]
                resi = transforms.Resize(osize, transforms.InterpolationMode.BICUBIC)
                if h < 256 or w < 256:
                    condition = resi(condition)
                if hg < 256 or wg < 256:
                    gt = resi(gt)

                
        return {'adap': condition, 'gt': gt, 'A_paths': A_path, 'B_paths': B_path,'embed': embed}

    def __len__(self):
        """Return the total number of images in the dataset."""
        return max(self.A_size, self.B_size)
    
    def load_flist(self, flist):
        if isinstance(flist, list):
            return flist

        # flist: image file path, image directory path, text file flist path
        if isinstance(flist, str):
            if os.path.isdir(flist):
                return [p for ext in self.exts for p in Path(f'{flist}').glob(f'**/*.{ext}')]

            if os.path.isfile(flist):
                try:
                    return np.genfromtxt(flist, dtype=np.str, encoding='utf-8')
                except:
                    return [flist]
        return []

    def cv2equalizeHist(self, img):
        (b, g, r) = cv2.split(img)
        b = cv2.equalizeHist(b)
        g = cv2.equalizeHist(g)
        r = cv2.equalizeHist(r)
        img = cv2.merge((b, g, r))
        return img

    def to_tensor(self, img):
        img = Image.fromarray(img)  # returns an image object.
        img_t = TF.to_tensor(img).float()
        return img_t

    def load_name(self, index, sub_dir=False):
        if self.condition:
            # condition
            name = self.input[index]
            if sub_dir == 0:
                return os.path.basename(name)
            elif sub_dir == 1:
                path = os.path.dirname(name)
                sub_dir = (path.split("/"))[-1]
                return sub_dir+"_"+os.path.basename(name)

    def get_patch(self, image_list, patch_size):
        i = 0
        h, w = image_list[0].shape[:2]
        rr = random.randint(0, h-patch_size)
        cc = random.randint(0, w-patch_size)
        for img in image_list:
            image_list[i] = img[rr:rr+patch_size, cc:cc+patch_size, :]
            i += 1
        return image_list

    def pad_img(self, img_list, patch_size, block_size=8):
        i = 0
        for img in img_list:
            img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            h, w = img.shape[:2]
            bottom = 0
            right = 0
            if h < patch_size:
                bottom = patch_size-h
                h = patch_size
            if w < patch_size:
                right = patch_size-w
                w = patch_size
            bottom = bottom + (h // block_size) * block_size + \
                (block_size if h % block_size != 0 else 0) - h
            right = right + (w // block_size) * block_size + \
                (block_size if w % block_size != 0 else 0) - w
            img_list[i] = cv2.copyMakeBorder(
                img, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            i += 1
        return img_list

    def get_pad_size(self, index, block_size=8):
        img = Image.open(self.input[index])
        patch_size = self.image_size
        img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        bottom = 0
        right = 0
        if h < patch_size:
            bottom = patch_size-h
            h = patch_size
        if w < patch_size:
            right = patch_size-w
            w = patch_size
        bottom = bottom + (h // block_size) * block_size + \
            (block_size if h % block_size != 0 else 0) - h
        right = right + (w // block_size) * block_size + \
            (block_size if w % block_size != 0 else 0) - w
        return [bottom, right]
