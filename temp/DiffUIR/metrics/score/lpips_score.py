import lpips
import os
import argparse
from PIL import Image
from torchvision import transforms
import torch
import numpy as np
import sys

# ----------------------------------------------------------------------
# 1. Initialize LPIPS Metric
# ----------------------------------------------------------------------

# Initialize the LPIPS model once. 
# We use the 'alex' network, which is the default and a popular choice.
try:
    loss_fn_alex = lpips.LPIPS(net='alex')
except Exception as e:
    print("Error initializing LPIPS model. Make sure the 'lpips' package and its dependencies (like PyTorch) are correctly installed.")
    print(f"Details: {e}")
    # Exit if the metric cannot be initialized
    sys.exit(1)

# ----------------------------------------------------------------------
# 2. Helper Functions
# ----------------------------------------------------------------------

def load_image_and_preprocess(path):
    """
    Loads an image, converts it to a PyTorch Tensor, and normalizes it to [-1, 1].
    
    LPIPS requires input images to be in the range [-1, 1] and have shape [1, C, H, W].
    """
    # Load image and convert to RGB
    img = Image.open(path).convert('RGB')
    
    # Define the necessary preprocessing steps
    transform = transforms.Compose([
        # ToTensor converts image to [C, H, W] and scales pixels from [0, 255] to [0.0, 1.0]
        transforms.ToTensor(), 
        # Normalize converts [0, 1] range to [-1, 1] range, (x - 0.5) / 0.5 = 2x - 1
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
    ])
    
    # Apply transformation and add a batch dimension: [1, C, H, W]
    return transform(img).unsqueeze(0)

def compute_lpips_for_directories(dir0_path, dir1_path):
    """
    Calculates the mean LPIPS score between corresponding images in two folders.
    
    Args:
        dir0_path (str): Path to the Ground Truth (Reference) image directory.
        dir1_path (str): Path to the Restored (Test) image directory.
    
    Returns:
        float or None: The mean LPIPS score, or None if calculation fails.
    """
    
    # Check for GPU and set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    loss_fn_alex.to(device)
    print(f"Using device: {device}")
    
    # Get a list of all relevant files in the Ground Truth folder
    files = sorted([f for f in os.listdir(dir0_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])
    
    lpips_scores = []
    
    if not files:
        print(f"Error: No image files found in the Ground Truth directory: {dir0_path}")
        return None

    print(f"Found {len(files)} potential image pairs to compare...")

    for i, filename in enumerate(files):
        # Create full paths for both images
        path0 = os.path.join(dir0_path, filename) # Ground Truth
        path1 = os.path.join(dir1_path, filename) # Restored
        
        # Ensure the corresponding file exists in the second directory
        if not os.path.exists(path1):
            print(f"Warning: Skipping {filename}. Not found in Restored directory: {dir1_path}")
            continue

        try:
            # Load and preprocess images, moving them to the selected device
            img0 = load_image_and_preprocess(path0).to(device)
            img1 = load_image_and_preprocess(path1).to(device)
            
            # Calculate the LPIPS distance
            d = loss_fn_alex(img0, img1) 
            
            # Extract the scalar value and append to the list
            lpips_scores.append(d.item())
            
            # Optional: Print progress every 100 images
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1} / {len(files)} pairs...")
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue

    if lpips_scores:
        mean_lpips = np.mean(lpips_scores)
        print("\n" + "-"*40)
        print(f"✅ LPIPS Calculation Complete")
        print(f"Total pairs processed: {len(lpips_scores)}")
        print(f"Mean LPIPS Score: {mean_lpips:.4f}")
        print("-"*40)
        return mean_lpips
    else:
        print("\nNo LPIPS scores were calculated successfully. Check directory paths and image file types.")
        return None

# ----------------------------------------------------------------------
# 3. Main Execution Block
# ----------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Calculate the mean LPIPS score between paired images in two directories.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--dir0', 
        type=str, 
        default='/home/ven073/anju/temp/DiffUIR/result/test',
        help='Path to the Ground Truth (Reference) image directory.'
    )
    parser.add_argument(
        '--dir1', 
        type=str, 
        default='/scratch3/ven073/term1_inputs/datanew/test/blur/target',
        help='Path to the Restored (Test) image directory.'
    )
    
    args = parser.parse_args()

    director0='/home/ven073/anju/temp/DiffUIR/result/test'
    director1='/scratch3/ven073/term1_inputs/datanew/test/noise/target'
    
    # Run the main calculation function
    compute_lpips_for_directories(director0, director1)