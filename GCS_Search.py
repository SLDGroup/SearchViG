import torch
import numpy as np
import os
import logging
import argparse
from sklearn.cluster import KMeans
from scipy.sparse.linalg import eigsh
from scipy.sparse import csgraph, csr_matrix
import warnings
import time

# --- Imports from your base code ---
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

# --- Setup ---
warnings.filterwarnings('ignore')
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Stem(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Stem, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_dim, output_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(output_dim // 2),
            nn.GELU(),
            nn.Conv2d(output_dim // 2, output_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(output_dim),
            nn.GELU(),
        )
    def forward(self, x):
        return self.stem(x)

def _compute_adjacency_gap_from_sparse_matrix(sparse_adj):
    """Helper to compute spectral gap (λ1-λ2) on a single connected component."""
    try:
        if sparse_adj.shape[0] < 2: return 0.0
        eigenvalues = eigsh(sparse_adj.astype(float), k=2, which='LM', return_eigenvectors=False)
        eigenvalues = np.sort(eigenvalues)[::-1]
        return (eigenvalues[0] - eigenvalues[1]) if len(eigenvalues) > 1 else 0.0
    except Exception:
        return 0.0

def calculate_adjacency_spectral_gap(adj_matrix: torch.Tensor) -> float:
    """Adjacency spectral gap (λ1 - λ2) on the largest connected component."""
    adj_matrix_np = adj_matrix.cpu().numpy()
    if adj_matrix_np.sum() == 0:
        return 0.0

    sparse_adj = csr_matrix(adj_matrix_np)
    n_components, labels = csgraph.connected_components(csgraph=sparse_adj, directed=False)

    target_adj = sparse_adj
    if n_components > 1:
        unique_labels, counts = np.unique(labels, return_counts=True)
        largest_cc_label = unique_labels[counts.argmax()]
        largest_cc_indices = np.where(labels == largest_cc_label)[0]
        adj_subgraph_np = adj_matrix_np[largest_cc_indices][:, largest_cc_indices]
        target_adj = csr_matrix(adj_subgraph_np)

    return _compute_adjacency_gap_from_sparse_matrix(target_adj)

# --- Graph Construction Methods --- ## Can add more graph construction methods here for further testing/tuning
def get_node_connections(H, W, connection_logic):
    N = H * W
    adj = torch.zeros((N, N), device=device)
    for i in range(N):
        neighbors = connection_logic(i, H, W)
        for j in neighbors:
            adj[i, j] = 1
            adj[j, i] = 1
    return adj

def construct_svga(features, k, resolution):
    H, W = resolution
    def logic(i, H, W):
        neighbors = []
        row, col = i // W, i % W
        for hop in range(k, max(H, W), k):
            if col + hop < W: neighbors.append(i + hop)
            if col - hop >= 0: neighbors.append(i - hop)
            if row + hop < H: neighbors.append(i + hop * W)
            if row - hop >= 0: neighbors.append(i - hop * W)
        return list(set(neighbors))
    return get_node_connections(H, W, lambda i, h, w: logic(i, h, w))

def construct_mgc(features, k, resolution):
    H, W = resolution
    def logic(i, H, W):
        neighbors = []
        row, col = i // W, i % W
        if col + k < W: neighbors.append(i + k)
        if col - k >= 0: neighbors.append(i - k)
        if row + k < H: neighbors.append(i + k * W)
        if row - k >= 0: neighbors.append(i - k * W)
        return neighbors
    return get_node_connections(H, W, lambda i, h, w: logic(i, h, w))

def construct_dagc(features, k, resolution):
    H, W = resolution
    N, C = features.shape
    h_mid, w_mid = H // 2, W // 2
    x_reshaped = features.view(1, H, W, C).permute(0, 3, 1, 2)
    x_rolled = torch.roll(x_reshaped, shifts=(h_mid, w_mid), dims=(2, 3)).permute(0, 2, 3, 1).reshape(N, C)
    dists = torch.norm(features - x_rolled, p=1, dim=1)
    mean_dist, std_dist = dists.mean(), dists.std()
    threshold = mean_dist - std_dist
    def logic(i, H, W):
        neighbors = []
        node_feat = features[i]
        row, col = i // W, i % W
        for hop in range(k, max(H, W), k):
            potential_neighbors = []
            if col + hop < W: potential_neighbors.append(i + hop)
            if col - hop >= 0: potential_neighbors.append(i - hop)
            if row + hop < H: potential_neighbors.append(i + hop * W)
            if row - hop >= 0: potential_neighbors.append(i - hop * W)
            for neighbor_idx in potential_neighbors:
                if torch.norm(node_feat - features[neighbor_idx], p=1) < threshold:
                    neighbors.append(neighbor_idx)
        return list(set(neighbors))
    return get_node_connections(H, W, lambda i, h, w: logic(i, h, w))

def construct_lsgc(features, k, resolution):
    H, W = resolution
    def logic(i, H, W):
        neighbors = []
        row, col = i // W, i % W
        max_bit = max(H.bit_length(), W.bit_length())
        for p in range(1, max_bit):
            hop = k**p - 1
            if hop <= 0 or hop >= max(H, W): continue # Add check for hop > 0 and bounds
            if col + hop < W: neighbors.append(i + hop)
            if col - hop >= 0: neighbors.append(i - hop)
            if row + hop < H: neighbors.append(i + hop * W)
            if row - hop >= 0: neighbors.append(i - hop * W)
        return list(set(neighbors))
    return get_node_connections(H, W, lambda i, h, w: logic(i, h, w))
    
def construct_agc(features, k, resolution):
    H, W = resolution
    N, C = features.shape
    adj = torch.zeros((N, N), device=device)
    temperature = 1.0
    local_adj = construct_mgc(features, k, resolution)
    x_reshaped = features.view(H, W, C)
    max_bit = max(H.bit_length(), W.bit_length())
    for p in range(1, max_bit):
        hop = 2**p
        if hop >= max(H, W): break
        neighbor_v = torch.roll(x_reshaped, shifts=-hop, dims=0)
        dist_v = torch.norm(x_reshaped - neighbor_v, p=1, dim=2)
        gate_v = torch.exp(-dist_v / (temperature + 1e-6))
        neighbor_h = torch.roll(x_reshaped, shifts=-hop, dims=1)
        dist_h = torch.norm(x_reshaped - neighbor_h, p=1, dim=2)
        gate_h = torch.exp(-dist_h / (temperature + 1e-6))
        adj_v = (gate_v > 0.5).float()
        adj_h = (gate_h > 0.5).float()
        for r in range(H):
            for c in range(W):
                i = r * W + c
                if adj_v[r, c] > 0:
                    neighbor_idx = ((r + hop) % H) * W + c
                    adj[i, neighbor_idx] = 1
                if adj_h[r, c] > 0:
                    neighbor_idx = r * W + ((c + hop) % W)
                    adj[i, neighbor_idx] = 1
    return torch.max(adj + adj.T, local_adj)

def construct_knn(features, k, resolution):
    N = features.shape[0]
    if N <= k: return torch.ones((N, N), device=device) - torch.eye(N, device=device)
    sim = F.cosine_similarity(features.unsqueeze(1), features.unsqueeze(0), dim=-1)
    top_k_indices = torch.topk(sim, k=k+1, dim=1).indices
    adj = torch.zeros((N, N), device=device)
    rows = torch.arange(N, device=device).view(-1, 1).expand_as(top_k_indices)
    adj[rows, top_k_indices] = 1
    adj.fill_diagonal_(0)
    return (adj + adj.T).clamp(0, 1)

def construct_wignet(features, k, resolution):
    H, W = resolution
    N, C = features.shape
    adj = torch.zeros((N, N), device=device)
    window_size = 8
    for h_start in range(0, H, window_size):
        for w_start in range(0, W, window_size):
            h_end, w_end = min(h_start + window_size, H), min(w_start + window_size, W)
            window_indices = [r * W + c for r in range(h_start, h_end) for c in range(w_start, w_end)]
            if not window_indices: continue
            window_features = features[window_indices, :]
            window_adj = construct_knn(window_features, min(k, len(window_indices)-1), None)
            for i_local, i_global in enumerate(window_indices):
                for j_local, j_global in enumerate(window_indices):
                    if window_adj[i_local, j_local] > 0:
                        adj[i_global, j_global] = 1
    return adj

def construct_clustered_knn(features, k, resolution):
    n_clusters = 4
    N = features.shape[0]
    adj = torch.zeros((N, N), device=device)
    if N < n_clusters or N <= k: return construct_knn(features, min(k, N-1 if N>0 else 0), resolution)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit(features.cpu().numpy())
    labels = torch.from_numpy(kmeans.labels_).to(device)
    for i in range(n_clusters):
        cluster_mask = (labels == i)
        cluster_indices = torch.where(cluster_mask)[0]
        if len(cluster_indices) <= k: continue
        cluster_adj = construct_knn(features[cluster_mask, :], k, None)
        idx_grid = torch.meshgrid(cluster_indices, cluster_indices, indexing='ij')
        adj[idx_grid] = cluster_adj
    return adj

def run_search(num_images, k_axial, k_neighbor):
    imagenet_path = os.path.expandvars("../../Datasets/ILSVRC/Data/CLS-LOC/val")
    log_file = "GCS_results.txt"
    logging.basicConfig(level=logging.INFO, format='%(message)s', handlers=[logging.FileHandler(log_file, mode='w'), logging.StreamHandler()])
    
    start_time = time.time()
    logging.info(f"--- GCS Starting at {time.ctime(start_time)} ---")

    if not os.path.exists(imagenet_path):
        logging.error(f"Error: ImageNet path not found at '{imagenet_path}'")
        return

    logging.info("[Setup] Loading ImageNet data...")
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD)])
    dataset = datasets.ImageFolder(imagenet_path, transform=transform)
    subset_indices = list(range(num_images))
    subset = torch.utils.data.Subset(dataset, subset_indices)
    data_loader = torch.utils.data.DataLoader(subset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    logging.info(f"[Setup] Data loader created for {num_images} images.")
    
    feature_extractor = Stem(input_dim=3, output_dim=64).to(device)
    feature_extractor.eval()

    resolutions = [(56, 56), (28, 28), (14, 14), (7, 7)]
    methods = { 
        "SVGA": (construct_svga, [4, 8]),
        "MGC": (construct_mgc, k_axial),
        "DAGC": (construct_dagc, k_axial),
        "LSGC": (construct_lsgc, [3, 4]),
        "AGC": (construct_agc, k_axial),
        "KNN": (construct_knn, k_neighbor),
        "WiGNet": (construct_wignet, k_neighbor),
        "ClusteredKNN": (construct_clustered_knn, k_neighbor)
    } # Can add more graph construction methods here for further testing/tuning

    logging.info(f"Device: {device}")
    
    header = f"{'Resolution':<12} | {'Method':<25} | {'K Value':<10} | {'Avg Adjacency Gap':<20}"

    for H, W in resolutions:
        N = H * W
        logging.info(f"\n--- Processing {H}x{W} resolution ---\n")
        logging.info(header)
        logging.info("-" * (len(header) + 4))
        best_adjacency_score = -1.0
        best_adjacency_method = "None"

        for name, (method_func, k_list) in methods.items():
            for k in k_list:
                if N <= k: continue

                adjacency_scores = []
                with torch.no_grad():
                    for batch_idx, (images, _) in enumerate(data_loader):
                        images = images.to(device)
                        base_features = feature_extractor(images)
                        res_features = F.adaptive_avg_pool2d(base_features, (H, W))

                        for i in range(res_features.shape[0]):
                            features_flat = res_features[i].permute(1, 2, 0).reshape(N, -1)
                            features_flat = F.normalize(features_flat, p=2, dim=1)

                            graph_features = features_flat if name not in ["SVGA", "MGC", "LSGC"] else None

                            adj_matrix = method_func(graph_features, k, resolution=(H, W))
                            adjacency_scores.append(calculate_adjacency_spectral_gap(adj_matrix))

                avg_adjacency = np.mean(adjacency_scores)
                logging.info(f"{f'{H}x{W}':<12} | {name:<25} | {k:<10} | {avg_adjacency:<20.6f}")

                if avg_adjacency > best_adjacency_score:
                    best_adjacency_score = avg_adjacency
                    best_adjacency_method = f"{name} (K={k})"

        logging.info("-" * (len(header) + 4))
        logging.info(f"Best for {H}x{W}: '{best_adjacency_method}' (adjacency gap: {best_adjacency_score:.6f})")
        logging.info("-" * (len(header) + 4))

    end_time = time.time()
    duration = end_time - start_time
    logging.info(f"\n✅ Search complete.")
    logging.info(f"--- GCS Finished at {time.ctime(end_time)} ---")
    logging.info(f"Total Run Time: {duration:.2f} seconds ({duration/60:.2f} minutes)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="GCS script.")
    parser.add_argument('--num_images', type=int, default=500, help='Number of images from ImageNet to use for analysis.')
    parser.add_argument('--k_axial', type=int, nargs='+', default=[1, 2, 4, 8], help='List of K values (hop distances) to test for axial methods.')
    parser.add_argument('--k_neighbor', type=int, nargs='+', default=[3, 5, 9], help='List of K values (neighbor counts) to test for KNN-based methods.')
    # Can add more search space parameters here for further testing/tuning
    args = parser.parse_args()
    run_search(num_images=args.num_images, k_axial=args.k_axial, k_neighbor=args.k_neighbor)