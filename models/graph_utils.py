import logging

import mne
import numpy as np
import torch

logger = logging.getLogger(__name__)

def get_adjacency_matrix(montage_name='GSN-HydroCel-128', sigma=0.1, threshold=0.5):
    """
    Computes the adjacency matrix for the EEG channels based on 3D positions.
    
    Args:
        montage_name (str): Name of the standard montage in MNE.
        sigma (float): Width of the Gaussian kernel for distance-to-weight conversion.
        threshold (float): Threshold to zero out small weights for sparsity.
        
    Returns:
        torch.Tensor: Normalized Laplacian matrix (N, N).
    """
    try:
        montage = mne.channels.make_standard_montage(montage_name)
    except Exception as e:
        logger.error(f"Failed to load montage {montage_name}: {e}")
        raise e
        
    # Get 3D positions
    # positions is a dict: ch_name -> array([x, y, z])
    pos_dict = montage.get_positions()['ch_pos']
    ch_names = list(pos_dict.keys())
    n_nodes = len(ch_names)
    
    # We need to ensure the order matches the dataset's channel order.
    # The dataset loads MNE raw files which usually follow the montage provided during preprocessing.
    # For now, we assume the graph nodes follow the standard montage order or the intersection.
    # Note: If the actual data has fewer channels, we might need to subset this matrix later.
    
    coords = np.array(list(pos_dict.values())) # (N, 3)
    
    # Compute pairwise Euclidean distances
    # dist[i, j] = ||p_i - p_j||
    # Using broadcasting: (N, 1, 3) - (1, N, 3) -> (N, N, 3) -> norm -> (N, N)
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    
    # Convert distances to weights using Gaussian kernel
    # W_ij = exp( - dist_ij^2 / (2 * sigma^2) )
    # Normalize distances first? Or assume meters. MNE uses meters.
    # Distances are small (e.g. 0.2m).
    
    adj = np.exp(- (dist_mat ** 2) / (2 * (sigma ** 2)))
    
    # Remove self-loops (diagonal = 1 from exp(0)) temporarily or keep them?
    # Usually A does not have self-loops, but A_hat = A + I does.
    np.fill_diagonal(adj, 0)
    
    # Thresholding for sparsity
    adj[adj < threshold] = 0
    
    # Add self-loops back ( A_hat = A + I )
    adj = adj + np.eye(n_nodes)
    
    # Normalize: D^(-1/2) * A_hat * D^(-1/2)
    degrees = np.sum(adj, axis=1)
    d_inv_sqrt = np.power(degrees, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = np.diag(d_inv_sqrt)
    
    norm_adj = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
    
    return torch.tensor(norm_adj, dtype=torch.float32), ch_names
