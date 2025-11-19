import os
import torch
import numpy as np
from PIL import Image
import pyiqa # The recommended IQA toolbox

# --- Configuration ---
# 1. Set the path to the folder containing your restored images
IMAGE_FOLDER = '/home/ven073/anju/temp/DiffUIR/result/test' 
# 2. Set device to GPU if available, otherwise CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_musiq_scores(folder_path, device):
    """
    Calculates the MUSIQ score for all images in the specified folder.
    """
    
    musiq_results = {}
    
    # Initialize the MUSIQ metric model
    # PyIQA automatically handles downloading and loading the weights.
    try:
        # MUSIQ model trained on the AVA aesthetic dataset (often used for general quality)
        iqa_metric = pyiqa.create_metric('musiq', device=device)
        print(f"MUSIQ model loaded on {device}. Scoring range: [1, 10] (Higher is better).")
    except Exception as e:
        print(f"Error loading MUSIQ model: {e}")
        return {}

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            file_path = os.path.join(folder_path, filename)
            
            try:
                # 1. Load the image using PIL and convert to RGB
                img = Image.open(file_path).convert('RGB')
                
                # 2. Convert to PyTorch Tensor and normalize (0-1 range)
                # MUSIQ is unique in that it handles images of varying resolutions/aspect ratios.
                img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                
                # Add batch dimension: [C, H, W] -> [N, C, H, W]
                img_tensor = img_tensor.unsqueeze(0).to(device)

                # 3. Compute the MUSIQ score
                with torch.no_grad():
                    # The score is returned as a single-element tensor
                    score_tensor = iqa_metric(img_tensor)
                    score = score_tensor.item()
                
                musiq_results[filename] = score
                print(f"Processed {filename}: MUSIQ = {score:.4f}")

            except Exception as e:
                musiq_results[filename] = f"Error: {e}"
                print(f"Error processing {filename}: {e}")

    return musiq_results


if __name__ == '__main__':
    if not os.path.isdir(IMAGE_FOLDER):
        print(f"Error: The folder path '{IMAGE_FOLDER}' does not exist.")
        # Replace this with a real path to your images
        # e.g., IMAGE_FOLDER = '/home/user/my_restored_images' 
    else:
        print(f"\n--- Starting MUSIQ calculation in folder: {IMAGE_FOLDER} ---")
        
        all_scores = calculate_musiq_scores(IMAGE_FOLDER, DEVICE)

        valid_scores = [score for score in all_scores.values() if isinstance(score, float)]

        print("\n--- Final Results ---")
        for filename, score in all_scores.items():
            print(f"**{filename}**: {score:.4f}" if isinstance(score, float) else f"**{filename}**: {score}")

        print("\n------------------------------")
        if valid_scores:
            overall_musiq = np.mean(valid_scores)
            print(f"**Average MUSIQ (Across {len(valid_scores)} Images): {overall_musiq:.4f}**")
            print("------------------------------")
        else:
            print("**No valid MUSIQ scores were calculated.**")