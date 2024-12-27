import os
import cv2
import numpy as np
isic_root_dir = "Datasets_HSN/ISIC/ISIC2018_Task1-2_Training_Input"


def vis_isic(isic_root_dir):
    # Get the class folders (1, 2, 3)
    class_folders = sorted(os.listdir(isic_root_dir))
    
    # Create output directory for visualization
    vis_dir = "logs/vis_isic"
    os.makedirs(vis_dir, exist_ok=True)
    
    class_folders = [str(i) for i in range(1, 4)]
    for class_folder in class_folders:
        class_path = os.path.join(isic_root_dir, class_folder)
        img_files = sorted([f for f in os.listdir(class_path) if f.endswith('.jpg')])
        
        # Take first 100 images for visualization, if there are less than 100 images, take all
        vis_files = img_files[:100] if len(img_files) >= 100 else img_files
        
        # Create class visualization directory
        class_vis_dir = os.path.join(vis_dir, class_folder)
        os.makedirs(class_vis_dir, exist_ok=True)
        
        for i, img_file in enumerate(vis_files):
            # Load image
            img_path = os.path.join(class_path, img_file)
            img = cv2.imread(img_path)
            
            # Get corresponding mask path
            img_id = img_file.split('.')[0]
            mask_path = os.path.join("Datasets_HSN/ISIC/ISIC2018_Task1_Training_GroundTruth", 
                                   f"{img_id}_segmentation.png")
            
            # Load and process mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask >= 128).astype('uint8') * 255
            

            # Create side-by-side visualization of image and mask
            vis_img = np.zeros((img.shape[0], img.shape[1]*2, 3), dtype=np.uint8)
            vis_img[:, :img.shape[1]] = img
            vis_img[:, img.shape[1]:] = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            
            # Calculate grid position
            row = i // 20  # 20 columns
            col = i % 20
            
            if row >= 10:  # Only show first 10 rows
                continue
                
            # Save individual visualization
            vis_path = os.path.join(class_vis_dir, f"{img_id}_vis.jpg")
            cv2.imwrite(vis_path, vis_img)
            
            # If this is the last image in the grid, create the full grid visualization
            if i == (10 * 20 - 1) or i == len(vis_files) - 1:
                # Create empty grid
                cell_height = 128  # Can adjust these dimensions as needed
                cell_width = 256   # Double width to accommodate both image and mask
                grid = np.zeros((cell_height * 10, cell_width * 20, 3), dtype=np.uint8)
                
                # Fill grid with resized visualizations
                for idx in range(min(len(vis_files), 10 * 20)):
                    r = idx // 20
                    c = idx % 20
                    vis_path = os.path.join(class_vis_dir, f"{vis_files[idx].split('.')[0]}_vis.jpg")
                    if os.path.exists(vis_path):
                        cell = cv2.imread(vis_path)
                        cell = cv2.resize(cell, (cell_width, cell_height))
                        grid[r*cell_height:(r+1)*cell_height, 
                             c*cell_width:(c+1)*cell_width] = cell
                
                # Save grid visualization
                grid_path = os.path.join(class_vis_dir, f"grid_visualization.jpg")
                cv2.imwrite(grid_path, grid)
        




if __name__ == "__main__":
    vis_isic(isic_root_dir)
