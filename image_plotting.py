#Another utils
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt


def plot_images(images, n=None, titles=None, figsize=(12, 6), cmap='gray', 
                normalize=False, denormalize=False, mean=0.5, std=0.5):
    """
    Plot multiple images in a grid layout.
    
    Parameters:
    -----------
    images : array-like
        Array of images. Can be:
        - numpy array of shape (N, H, W) or (N, H, W, C)
        - torch Tensor of shape (N, H, W) or (N, C, H, W)
        - list of images
    n : int, optional
        Number of images to plot. If None, plots all images (max 64)
    titles : list, optional
        List of titles for each subplot
    figsize : tuple, optional
        Figure size (width, height)
    cmap : str, optional
        Colormap for grayscale images
    normalize : bool, optional
        Whether to normalize images to [0, 1] range
    denormalize : bool, optional
        Whether to denormalize images (reverse normalization)
    mean : float, optional
        Mean used for denormalization (if denormalize=True)
    std : float, optional
        Standard deviation used for denormalization (if denormalize=True)
    """
    
    # Convert to numpy array if it's a torch tensor
    if torch.is_tensor(images):
        images = images.detach().cpu().numpy()
    
    # Ensure images is a numpy array
    images = np.array(images)
    
    # Determine number of images to plot
    if n is None:
        n = min(len(images), 64)  # Limit to 64 images max
    else:
        n = min(n, len(images))
    
    # Calculate grid dimensions
    cols = min(n, 8)  # Max 8 columns
    rows = (n + cols - 1) // cols  # Ceiling division
    
    # Adjust figsize based on number of images
    if figsize is None:
        figsize = (cols * 2, rows * 2)
    
    # Create figure
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    # Handle case when there's only one image
    if n == 1:
        axes = np.array([axes])
    
    # Flatten axes array for easy iteration
    if rows > 1 and cols > 1:
        axes = axes.flatten()
    elif rows == 1:
        axes = axes
    else:
        axes = axes
    
    # Process and plot each image
    for i in range(n):
        img = images[i]
        
        # Handle different image formats
        if img.ndim == 4:  # (N, C, H, W) format
            img = img[0]  # Take first channel if multiple channels
        elif img.ndim == 3 and img.shape[0] in [1, 3]:  # (C, H, W)
            img = img.transpose(1, 2, 0)  # Convert to (H, W, C)
        
        # Denormalize if requested
        if denormalize:
            img = img * std + mean
        
        # Normalize to [0, 1] if requested
        if normalize:
            img_min = img.min()
            img_max = img.max()
            if img_max - img_min > 0:
                img = (img - img_min) / (img_max - img_min)
        
        # Ensure pixel values are in valid range
        img = np.clip(img, 0, 1)
        
        # Plot image
        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
            # Grayscale image
            axes[i].imshow(img.squeeze(), cmap=cmap)
        else:
            # Color image
            axes[i].imshow(img)
        
        # Set title if provided
        if titles is not None and i < len(titles):
            axes[i].set_title(titles[i])
        else:
            axes[i].set_title(f'Image {i+1}')
        
        # Remove axis ticks
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    
    # Hide unused subplots
    for i in range(n, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()
    
    return fig

# Additional specialized plotting functions

def plot_comparison(original_images, generated_images, n=8, titles=None):
    """
    Plot comparison between original and generated images.
    
    Parameters:
    -----------
    original_images : array-like
        Array of original images
    generated_images : array-like
        Array of generated images
    n : int
        Number of comparison pairs to plot
    titles : tuple, optional
        Tuple of (original_title, generated_title)
    """
    n = min(n, len(original_images), len(generated_images))
    
    if titles is None:
        titles = ('Original', 'Generated')
    
    fig, axes = plt.subplots(2, n, figsize=(n * 2, 4))
    
    if n == 1:
        axes = axes.reshape(2, 1)
    
    # Plot originals
    for i in range(n):
        img = original_images[i]
        if torch.is_tensor(img):
            img = img.detach().cpu().numpy()
        
        if img.ndim == 3 and img.shape[0] in [1, 3]:
            img = img.transpose(1, 2, 0)
        
        axes[0, i].imshow(img.squeeze(), cmap='gray')
        axes[0, i].set_title(f'{titles[0]} {i+1}')
        axes[0, i].axis('off')
    
    # Plot generated
    for i in range(n):
        img = generated_images[i]
        if torch.is_tensor(img):
            img = img.detach().cpu().numpy()
        
        if img.ndim == 3 and img.shape[0] in [1, 3]:
            img = img.transpose(1, 2, 0)
        
        axes[1, i].imshow(img.squeeze(), cmap='gray')
        axes[1, i].set_title(f'{titles[1]} {i+1}')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_training_progress(images_list, epoch_list=None, n_per_epoch=5):
    """
    Plot images generated at different training epochs to show progress.
    
    Parameters:
    -----------
    images_list : list
        List of image arrays from different epochs
    epoch_list : list, optional
        List of epoch numbers corresponding to images_list
    n_per_epoch : int
        Number of images to show per epoch
    """
    n_epochs = len(images_list)
    n_per_epoch = min(n_per_epoch, len(images_list[0]))
    
    fig, axes = plt.subplots(n_epochs, n_per_epoch, 
                            figsize=(n_per_epoch * 2, n_epochs * 2))
    
    if n_epochs == 1:
        axes = axes.reshape(1, -1)
    
    for epoch_idx, epoch_images in enumerate(images_list):
        for img_idx in range(n_per_epoch):
            img = epoch_images[img_idx]
            if torch.is_tensor(img):
                img = img.detach().cpu().numpy()
            
            if img.ndim == 3 and img.shape[0] in [1, 3]:
                img = img.transpose(1, 2, 0)
            
            axes[epoch_idx, img_idx].imshow(img.squeeze(), cmap='gray')
            
            if epoch_idx == 0:
                axes[epoch_idx, img_idx].set_title(f'Sample {img_idx+1}')
            if img_idx == 0:
                if epoch_list:
                    axes[epoch_idx, img_idx].set_ylabel(f'Epoch {epoch_list[epoch_idx]}')
                else:
                    axes[epoch_idx, img_idx].set_ylabel(f'Epoch {epoch_idx}')
            
            axes[epoch_idx, img_idx].set_xticks([])
            axes[epoch_idx, img_idx].set_yticks([])
    
    plt.tight_layout()
    plt.show()