from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import hashlib
import json
import math
import platform
import subprocess
import uuid
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import flwr
from flwr.client import Client, ClientApp, NumPyClient
from flwr.common import (
    Context,
    FitIns,
    FitRes,
    Metrics,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from flwr.server.strategy.aggregate import aggregate
from flwr.simulation import run_simulation

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on {DEVICE}")
print(f"Flower {flwr.__version__} / PyTorch {torch.__version__}")

### Hyperparameter settings (SCAFFOLD, main runs with ten seeds on Tampere SAH1)
### SCAFFOLD with 16 local epochs (Appendix): identical to SCAFFOLD_main.py (8 local epochs) except for LOCAL_EPOCHS=16
### Hyperparameters: best trial of the BO with 16 local epochs (SCAFFOLD_tune_E16.py)
NUM_CLIENTS = 18
BATCH_SIZE = 64
NUM_ROUND = 100
LOCAL_EPOCHS = 16  # Number of local epochs (16, for the Appendix)
VAL_RATIO = 0.2
TEST_RATIO = 0.2
ETA_L: Optional[float] = 0.017658964513251104  # Client learning rate (best trial of the BO with 16 local epochs)
ETA: Optional[float] = 2.191166571769759  # Server learning rate (best trial of the BO with 16 local epochs)
LAMBDA_REG = 2.0
LAMBDA_CLS = 1.0
CLIENT_CV_DIR_BASE = Path("scaffold_client_cvs_sah1_main_E16")  # Base directory in which the client control variates are stored

### Settings specific to the Tampere dataset
RSS_PATH = Path(__file__).parent.parent.parent / "data" / "tampere" / "SAH1" / "SAH1_training_rss.csv"
COORD_PATH = Path(__file__).parent.parent.parent / "data" / "tampere" / "SAH1" / "SAH1_training_coordinates.csv"
MISSING_SIGNAL_VALUE = 100
MISSING_SIGNAL_FILL = -110.0
COORD_X_COL = 0
COORD_Y_COL = 1
COORD_FLOOR_COL = 3

### Non-IID partition settings (Dirichlet)
DIRICHLET_ALPHA = 0.0779
ZONE_NX = 3
ZONE_NY = 3
PARTITION_SEED = 0

### Parameters for the repeated simulations
BASE_RANDOM_SEED = 2025  # Base random seed
TRIAL_TIME = 10  # Number of simulation runs
OUTPUT_CSV_PATH = Path(__file__).parent.parent.parent / "results" / "SCAFFOLD_main_E16_sah1_AvgMetrics.csv"
TEST_CSV_PATH = Path(__file__).parent.parent.parent / "results" / "SCAFFOLD_main_E16_sah1_TestSummary.csv"
ROUND_CSV_PATH = Path(__file__).parent.parent.parent / "results" / "SCAFFOLD_main_E16_sah1_RoundMetrics.csv"  # Per-seed, per-round validation metrics (same format as the UJIIndoorLoc scripts; input of the per-seed AULC and MASD and of the divergence check)
RUN_META_PATH = Path(__file__).parent.parent.parent / "results" / "SCAFFOLD_main_E16_sah1_RunMeta.json"  # Provenance of the run (run ID, SHA-256 of the script and of the output CSV files, hyperparameters, library versions, and hashes of the initial weights of each seed)

# RANDOM_SEED of the current trial (managed as a global variable)
CURRENT_RANDOM_SEED = BASE_RANDOM_SEED

# CLIENT_CV_DIR of the current trial (separate for each trial)
CLIENT_CV_DIR = CLIENT_CV_DIR_BASE / "trial_0"


# ===========================================================================
# Dataset / data partition (Dirichlet zone partition of Tampere SAH1; same as in the tuning scripts)
# ===========================================================================
class FingerprintDataset(Dataset):
    def __init__(self, features: torch.Tensor, reg_targets: torch.Tensor, cls_targets: torch.Tensor) -> None:
        self.features = features
        self.reg_targets = reg_targets
        self.cls_targets = cls_targets

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {
            "features": self.features[index],
            "reg_target": self.reg_targets[index],
            "cls_target": self.cls_targets[index],
        }


@dataclass
class FederatedData:
    clients: Dict[int, Dict[str, FingerprintDataset]]
    test: FingerprintDataset
    num_features: int
    num_classes: int
    reg_target_mean: torch.Tensor
    reg_target_std: torch.Tensor
    class_mapping: torch.Tensor
    client_sizes: Dict[int, int]


def _stratified_split(indices: np.ndarray, labels: np.ndarray, test_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    test_indices: List[int] = []
    unique_labels = np.unique(labels[indices])
    for label in unique_labels:
        label_mask = labels[indices] == label
        label_indices = indices[label_mask]
        rng.shuffle(label_indices)
        n_test = int(round(len(label_indices) * test_ratio))
        if n_test >= len(label_indices):
            n_test = max(0, len(label_indices) - 1)
        if n_test == 0 and len(label_indices) > 1 and test_ratio > 0.0:
            n_test = 1
        test_indices.extend(label_indices[:n_test])
        train_indices.extend(label_indices[n_test:])
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return np.asarray(train_indices, dtype=np.int64), np.asarray(test_indices, dtype=np.int64)


def _stratified_train_val_split(indices: np.ndarray, labels: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if indices.size == 0:
        return indices, indices
    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    unique_labels = np.unique(labels[indices])
    for label in unique_labels:
        label_mask = labels[indices] == label
        label_indices = indices[label_mask]
        rng.shuffle(label_indices)
        n_val = int(round(len(label_indices) * val_ratio))
        if n_val >= len(label_indices):
            n_val = max(0, len(label_indices) - 1)
        if n_val == 0 and len(label_indices) > 1 and val_ratio > 0.0:
            n_val = 1
        val_indices.extend(label_indices[:n_val])
        train_indices.extend(label_indices[n_val:])
    if not val_indices and train_indices:
        val_indices.append(train_indices.pop())
    if not train_indices and val_indices:
        train_indices.append(val_indices.pop())
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return np.asarray(train_indices, dtype=np.int64), np.asarray(val_indices, dtype=np.int64)


def _make_dataset(indices: np.ndarray, features: torch.Tensor, reg_targets: torch.Tensor, cls_targets: torch.Tensor) -> FingerprintDataset:
    if indices.size == 0:
        empty = torch.empty((0, features.shape[1]), dtype=features.dtype)
        empty_reg = torch.empty((0, reg_targets.shape[1]), dtype=reg_targets.dtype)
        empty_cls = torch.empty((0,), dtype=cls_targets.dtype)
        return FingerprintDataset(empty, empty_reg, empty_cls)
    idx_tensor = torch.as_tensor(indices, dtype=torch.long)
    return FingerprintDataset(
        features.index_select(0, idx_tensor),
        reg_targets.index_select(0, idx_tensor),
        cls_targets.index_select(0, idx_tensor),
    )


def _compute_zone_labels(x: np.ndarray, y: np.ndarray, floor: np.ndarray, nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray]:
    """Divide the X-Y plane into an nx*ny grid of equal-width cells and form floor-zone classes by combining the cell with the floor.
    Returns: (class of each sample renumbered to 0..C-1, array of the original composite codes)."""
    def bin_coord(v: np.ndarray, n: int) -> np.ndarray:
        edges = np.linspace(v.min(), v.max(), n + 1)
        return np.clip(np.digitize(v, edges[1:-1]), 0, n - 1)

    xb = bin_coord(x, nx)
    yb = bin_coord(y, ny)
    zone = xb * ny + yb  # 0..nx*ny-1
    floor_codes, floor_idx = np.unique(floor, return_inverse=True)
    combined = floor_idx * (nx * ny) + zone
    class_codes, class_idx = np.unique(combined, return_inverse=True)
    return class_idx.astype(np.int64), class_codes.astype(np.int64)


def _dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int) -> Dict[int, np.ndarray]:
    """Assign the samples to num_clients pseudo-users by Dirichlet(alpha) over the floor-zone labels.
    Follows the label-distribution-skew generation of Hsu et al. (2019)."""
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        if idx_c.size == 0:
            continue
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        # Allocation of the remainder:
        # after floor(props * n), the remainder goes to the client with argmax(props).
        counts = np.floor(proportions * len(idx_c)).astype(int)
        while counts.sum() < len(idx_c):
            counts[int(np.argmax(proportions))] += 1
        pos = 0
        for k in range(num_clients):
            client_indices[k].extend(idx_c[pos:pos + counts[k]].tolist())
            pos += counts[k]
    partition = {k: np.asarray(sorted(ci), dtype=np.int64) for k, ci in enumerate(client_indices)}
    empty = [k for k, v in partition.items() if v.size == 0]
    if empty:
        raise ValueError(
            f"Dirichlet partition produced empty clients {empty} (alpha={alpha}). "
            "Increase alpha or change PARTITION_SEED."
        )
    return partition


def prepare_federated_data(num_clients: int, seed: int) -> FederatedData:
    if not RSS_PATH.exists():
        raise FileNotFoundError(f"RSS dataset not found at {RSS_PATH}")
    if not COORD_PATH.exists():
        raise FileNotFoundError(f"Coordinate dataset not found at {COORD_PATH}")

    # --- RSS features (no header; every column is an AP) ---
    features_np = pd.read_csv(RSS_PATH, header=None).to_numpy(dtype=np.float32, copy=True)
    features_np[features_np == MISSING_SIGNAL_VALUE] = MISSING_SIGNAL_FILL
    feature_mean = features_np.mean(axis=0)
    feature_std = features_np.std(axis=0)
    feature_std[feature_std == 0] = 1.0
    features_std = (features_np - feature_mean) / feature_std

    # --- Coordinates (no header; [X, Y, Z, floor]) ---
    coords_np = pd.read_csv(COORD_PATH, header=None).to_numpy()
    if coords_np.shape[0] != features_np.shape[0]:
        raise ValueError(
            f"Row mismatch: RSS has {features_np.shape[0]} rows, coords has {coords_np.shape[0]} rows"
        )
    x_coord = coords_np[:, COORD_X_COL].astype(np.float64)
    y_coord = coords_np[:, COORD_Y_COL].astype(np.float64)
    floor = coords_np[:, COORD_FLOOR_COL].astype(np.int64)

    # Regression target = (X, Y)
    reg_targets_np = np.stack([x_coord, y_coord], axis=1).astype(np.float32)
    reg_mean = reg_targets_np.mean(axis=0)
    reg_std = reg_targets_np.std(axis=0)
    reg_std[reg_std == 0] = 1.0
    reg_targets_std = (reg_targets_np - reg_mean) / reg_std

    # Classification target = floor-zone class (the same label as the one used for the Dirichlet partition)
    cls_targets_np, class_codes = _compute_zone_labels(x_coord, y_coord, floor, ZONE_NX, ZONE_NY)

    features_tensor = torch.from_numpy(features_std.astype(np.float32))
    reg_targets_tensor = torch.from_numpy(reg_targets_std.astype(np.float32))
    cls_targets_tensor = torch.from_numpy(cls_targets_np)
    class_mapping_tensor = torch.from_numpy(class_codes)
    reg_mean_tensor = torch.from_numpy(reg_mean.astype(np.float32))
    reg_std_tensor = torch.from_numpy(reg_std.astype(np.float32))

    # --- Dirichlet partition into pseudo-users (the partition seed is fixed independently of the training seed) ---
    partition = _dirichlet_partition(cls_targets_np, num_clients, DIRICHLET_ALPHA, PARTITION_SEED)

    clients: Dict[int, Dict[str, FingerprintDataset]] = {}
    client_sizes: Dict[int, int] = {}
    test_indices_list: List[np.ndarray] = []

    # From each pseudo-client, a stratified 20% goes to the test set; the rest is split into train/val (same protocol as UJIIndoorLoc)
    for client_id, client_all_indices in partition.items():
        client_sizes[client_id] = int(client_all_indices.size)
        train_indices_client, test_indices_client = _stratified_split(
            client_all_indices, cls_targets_np, TEST_RATIO, seed + client_id
        )
        if test_indices_client.size > 0:
            test_indices_list.append(test_indices_client)
        train_indices_client, val_indices_client = _stratified_train_val_split(
            train_indices_client, cls_targets_np, VAL_RATIO, seed + 10_000 + client_id
        )
        clients[client_id] = {
            "train": _make_dataset(train_indices_client, features_tensor, reg_targets_tensor, cls_targets_tensor),
            "val": _make_dataset(val_indices_client, features_tensor, reg_targets_tensor, cls_targets_tensor),
        }

    test_indices = (
        np.concatenate(test_indices_list).astype(np.int64)
        if test_indices_list
        else np.empty((0,), dtype=np.int64)
    )
    test_dataset = _make_dataset(test_indices, features_tensor, reg_targets_tensor, cls_targets_tensor)

    return FederatedData(
        clients=clients,
        test=test_dataset,
        num_features=features_tensor.shape[1],
        num_classes=int(class_codes.shape[0]),
        reg_target_mean=reg_mean_tensor,
        reg_target_std=reg_std_tensor,
        class_mapping=class_mapping_tensor,
        client_sizes=client_sizes,
    )


_FEDERATED_DATA_CACHE: FederatedData | None = None
_FEDERATED_DATA_CACHE_SEED: int | None = None


def get_federated_data() -> FederatedData:
    global _FEDERATED_DATA_CACHE, _FEDERATED_DATA_CACHE_SEED, CURRENT_RANDOM_SEED
    if _FEDERATED_DATA_CACHE is None or _FEDERATED_DATA_CACHE_SEED != CURRENT_RANDOM_SEED:
        _FEDERATED_DATA_CACHE = prepare_federated_data(NUM_CLIENTS, CURRENT_RANDOM_SEED)
        _FEDERATED_DATA_CACHE_SEED = CURRENT_RANDOM_SEED
    return _FEDERATED_DATA_CACHE


# ===========================================================================
# Model definition (same as in the scripts of the other methods)
# ===========================================================================
class FingerprintNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embedding = self.backbone(x)
        reg_out = self.reg_head(embedding)
        cls_logits = self.cls_head(embedding)
        return reg_out, cls_logits


# ===========================================================================
# Local training for SCAFFOLD: SGD with the SCAFFOLD correction term
# ===========================================================================
def _get_trainable_keys(net: nn.Module) -> List[str]:
    """Return the keys of state_dict that have gradients (requires_grad)."""
    trainable = {name for name, p in net.named_parameters() if p.requires_grad}
    return [k for k in net.state_dict().keys() if k in trainable]


def train_scaffold(
    net: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    learning_rate: float,
    server_cv: List[torch.Tensor],
    client_cv: List[torch.Tensor],
    reg_weight: float = LAMBDA_REG,
    cls_weight: float = LAMBDA_CLS,
    verbose: bool = False,
) -> None:
    """Train with SGD with the SCAFFOLD correction.

    Update rule: w <- w - eta * (grad f_i(w) - c_i + c)
    The control variate correction (c - c_i) is added to the ordinary SGD gradient.

    server_cv / client_cv have the same order and length as the *trainable parameters* of state_dict.
    The loss uses reduction=\"sum\" divided by the number of samples, so that train and test are normalized in the same way.
    """
    net.train()
    mse_loss = nn.MSELoss(reduction="sum")
    ce_loss = nn.CrossEntropyLoss(reduction="sum")

    # Get the trainable keys of state_dict and build a dictionary of the corresponding correction terms
    trainable_keys = _get_trainable_keys(net)
    correction_map: Dict[str, torch.Tensor] = {}
    for key, s_cv, c_cv in zip(trainable_keys, server_cv, client_cv):
        correction_map[key] = (s_cv.to(DEVICE) - c_cv.to(DEVICE))

    for epoch in range(epochs):
        running_loss = 0.0
        total_examples = 0
        for batch in trainloader:
            features = batch["features"].to(DEVICE)
            reg_target = batch["reg_target"].to(DEVICE)
            cls_target = batch["cls_target"].to(DEVICE)
            # Forward pass
            reg_pred, cls_logits = net(features)
            reg_component = mse_loss(reg_pred, reg_target)
            cls_component = ce_loss(cls_logits, cls_target)
            loss = (reg_weight * reg_component + cls_weight * cls_component) / features.size(0)
            # Backward pass
            net.zero_grad()
            loss.backward()
            # SCAFFOLD correction: grad <- grad + (c - c_i)  (applied in state_dict order)
            for name, param in net.named_parameters():
                if param.grad is not None and name in correction_map:
                    param.grad.data.add_(correction_map[name])
            # Update the parameters
            with torch.no_grad():
                for param in net.parameters():
                    if param.grad is not None:
                        param.data.sub_(learning_rate * param.grad.data)
            running_loss += loss.item() * features.size(0)
            total_examples += features.size(0)
        if verbose and total_examples > 0:
            epoch_loss = running_loss / total_examples
            print(f"Epoch {epoch + 1}: train loss {epoch_loss:.4f}")


# ===========================================================================
# Evaluation functions (same as in the scripts of the other methods)
# ===========================================================================
def test(
    net: nn.Module,
    dataloader: DataLoader,
    reg_scaler: Dict[str, torch.Tensor],
    reg_weight: float = LAMBDA_REG,
    cls_weight: float = LAMBDA_CLS,
) -> Tuple[float, float, float, float]:
    net.eval()
    mse_loss = nn.MSELoss(reduction="sum")
    ce_loss = nn.CrossEntropyLoss(reduction="sum")
    total_examples = 0
    total_loss = 0.0
    total_sq_error = 0.0
    total_abs_error = 0.0
    total_correct = 0
    reg_dim = int(reg_scaler["mean"].numel())
    mean = reg_scaler["mean"].to(DEVICE)
    std = reg_scaler["std"].to(DEVICE)
    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(DEVICE)
            reg_target = batch["reg_target"].to(DEVICE)
            cls_target = batch["cls_target"].to(DEVICE)
            reg_pred, cls_logits = net(features)
            reg_component = mse_loss(reg_pred, reg_target)
            cls_component = ce_loss(cls_logits, cls_target)
            loss = reg_weight * reg_component + cls_weight * cls_component
            total_loss += loss.item()
            total_examples += features.size(0)
            predictions = cls_logits.argmax(dim=1)
            total_correct += (predictions == cls_target).sum().item()
            reg_pred_orig = reg_pred * std + mean
            reg_target_orig = reg_target * std + mean
            diff = reg_pred_orig - reg_target_orig
            total_sq_error += diff.pow(2).sum(dim=1).sum().item()
            total_abs_error += diff.abs().sum().item()
    if total_examples == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    average_loss = total_loss / total_examples
    rmse = math.sqrt(total_sq_error / total_examples)
    mae = total_abs_error / (total_examples * reg_dim)
    accuracy = total_correct / total_examples
    return float(average_loss), float(rmse), float(mae), float(accuracy)


# ===========================================================================
# Helpers for handling parameters
# ===========================================================================
def set_parameters(net: nn.Module, parameters: List[np.ndarray]) -> None:
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def get_parameters(net: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


# ===========================================================================
# SCAFFOLD client
# ===========================================================================
class ScaffoldClient(NumPyClient):
    """Flower client for SCAFFOLD.

    The parameters received in fit() are the concatenation [model_params..., server_cv...].
    The return value is the concatenation [delta_y (= y_i - x)..., delta_c (= c_i_new - c_i_old)...].
    evaluate() uses only the first half as the model parameters.

    In a Flower simulation the clients are re-created at every round, so
    client_cv is stored on disk at CLIENT_CV_DIR/client_cv_{cid}.pt.
    """
    def __init__(
        self,
        cid: int,
        net: nn.Module,
        trainloader: DataLoader,
        valloader: DataLoader,
        reg_scaler: Dict[str, torch.Tensor],
    ) -> None:
        self.cid = cid
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.reg_scaler = {key: value.clone().detach() for key, value in reg_scaler.items()}
        # client_cv is loaded from disk at the beginning of fit(), so it is not kept here

    def _cv_path(self) -> Path:
        """Return the path of the control variate file of this client."""
        return CLIENT_CV_DIR / f"client_cv_{self.cid}.pt"

    def _load_client_cv(self, model_params: List[np.ndarray]) -> List[torch.Tensor]:
        """Load client_cv from disk. If it does not exist, initialize it with zeros in the same shapes as the trainable parameters (CPU)."""
        cv_path = self._cv_path()
        if cv_path.exists():
            loaded = torch.load(cv_path, map_location="cpu", weights_only=False)
            return loaded
        # First time: initialize with zeros on the CPU, in the same shapes as the trainable parameters of state_dict
        trainable_keys = _get_trainable_keys(self.net)
        sd = self.net.state_dict()
        return [torch.zeros(sd[k].shape, dtype=torch.float32) for k in trainable_keys]

    def _save_client_cv(self, client_cv: List[torch.Tensor]) -> None:
        """Save client_cv to disk."""
        torch.save(client_cv, self._cv_path())

    def get_parameters(self, config):
        return get_parameters(self.net)

    def fit(self, parameters, config):
        # --- Split the concatenated parameters into the first half (model) and the second half (server_cv) ---
        n_params = len(parameters) // 2
        model_params = parameters[:n_params]
        server_cv_np = parameters[n_params:]

        # Set the model parameters
        set_parameters(self.net, model_params)

        # Convert server_cv to torch.Tensor (in the order of the trainable keys of state_dict)
        trainable_keys = _get_trainable_keys(self.net)
        sd_keys = list(self.net.state_dict().keys())
        trainable_indices = [sd_keys.index(k) for k in trainable_keys]
        server_cv = [torch.from_numpy(server_cv_np[i]).float().cpu() for i in trainable_indices]

        # Load client_cv from disk (zeros if it does not exist)
        client_cv = self._load_client_cv(model_params)

        # Keep the model parameters before training (x), for all keys of state_dict
        x = [np.copy(p) for p in model_params]

        # Train with SGD with the SCAFFOLD correction
        local_epochs = LOCAL_EPOCHS
        if config and "local_epochs" in config:
            local_epochs = int(config["local_epochs"])

        train_scaffold(
            self.net,
            self.trainloader,
            epochs=local_epochs,
            learning_rate=ETA_L,
            server_cv=server_cv,
            client_cv=client_cv,
            reg_weight=LAMBDA_REG,
            cls_weight=LAMBDA_CLS,
        )

        # Model parameters after training (y_i), for all keys of state_dict
        y_i = get_parameters(self.net)

        # --- Update the control variate and compute the return values ---
        K = ETA_L * local_epochs * len(self.trainloader)  # η * K (total local steps)

        # Compute delta_y for all keys of state_dict
        server_update_x: List[np.ndarray] = []  # Δy = y_i - x
        for x_j, y_j in zip(x, y_i):
            server_update_x.append(y_j - x_j)

        # Control variate update for the trainable keys -> delta_c
        server_update_c_trainable: List[np.ndarray] = []
        new_client_cv: List[torch.Tensor] = []
        for c_i, c_s, idx in zip(client_cv, server_cv, trainable_indices):
            x_j_t = torch.from_numpy(x[idx]).float().cpu()
            y_j_t = torch.from_numpy(y_i[idx]).float().cpu()
            # c_i_new = c_i - c + (1 / (eta * K)) * (x - y_i)  (all computed on the CPU)
            c_i_new = c_i.cpu() - c_s.cpu() + (1.0 / K) * (x_j_t - y_j_t)
            new_client_cv.append(c_i_new)  # Kept as a CPU tensor
            server_update_c_trainable.append((c_i_new - c_i.cpu()).numpy())

        # Expand delta_c to the length of all keys of state_dict (zeros at the positions of non-trainable keys)
        server_update_c: List[np.ndarray] = [np.zeros_like(p) for p in x]
        for out_idx, sd_idx in enumerate(trainable_indices):
            server_update_c[sd_idx] = server_update_c_trainable[out_idx]

        # Save the control variate to disk
        self._save_client_cv(new_client_cv)

        # Return the concatenation [delta_y..., delta_c...] (the two halves have the same length)
        combined_updates = server_update_x + server_update_c
        return combined_updates, len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        # In evaluate, only the first half is used as the model parameters
        n_params = len(parameters) // 2
        model_params = parameters[:n_params]
        set_parameters(self.net, model_params)
        loss, rmse, mae, accuracy = test(
            self.net,
            self.valloader,
            self.reg_scaler,
            reg_weight=LAMBDA_REG,
            cls_weight=LAMBDA_CLS,
        )
        metrics = {"rmse": rmse, "mae": mae, "accuracy": accuracy}
        return float(loss), len(self.valloader.dataset), metrics


# ===========================================================================
# Data loaders / client factory
# ===========================================================================
def load_datasets(partition_id: int) -> Tuple[DataLoader, DataLoader, DataLoader]:
    federated_data = get_federated_data()
    if partition_id not in federated_data.clients:
        raise KeyError(f"Partition id {partition_id} not found")
    trainloader = DataLoader(federated_data.clients[partition_id]["train"], batch_size=BATCH_SIZE, shuffle=True)
    valloader = DataLoader(federated_data.clients[partition_id]["val"], batch_size=BATCH_SIZE, shuffle=False)
    testloader = DataLoader(federated_data.test, batch_size=BATCH_SIZE, shuffle=False)
    return trainloader, valloader, testloader


def client_fn(context: Context) -> Client:
    federated_data = get_federated_data()
    partition_id = context.node_config["partition-id"]
    trainloader, valloader, _ = load_datasets(partition_id=partition_id)
    net = FingerprintNet(federated_data.num_features, federated_data.num_classes).to(DEVICE)
    reg_scaler = {"mean": federated_data.reg_target_mean, "std": federated_data.reg_target_std}
    return ScaffoldClient(partition_id, net, trainloader, valloader, reg_scaler).to_client()


# ===========================================================================
# SCAFFOLD strategy (inherits from FedAvg)
# ===========================================================================
class ScaffoldStrategy(FedAvg):
    """Strategy that inherits from FedAvg and implements the server logic of SCAFFOLD.

    It holds the server control variate c and the global model parameters x:
    - configure_fit: distributes the concatenation [model_params, server_cv] to the clients
    - aggregate_fit: splits and aggregates [delta_y, delta_c] from the clients and applies
                     x <- x + ETA*avg(delta_y), c <- c + (S/N)*avg(delta_c)
    Note: both delta_y and delta_c are aggregated by a uniform mean over the participating clients (Algorithm 1 of the original paper).
    The return value is the concatenation [updated_x, server_cv] (evaluate uses the first half)
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._server_cv: List[np.ndarray] = []
        self._global_params: List[np.ndarray] = []
        self._initialized = False

    def initialize_parameters(self, client_manager):
        """Generate the initial parameters and initialize the server control variate with zeros."""
        federated_data = get_federated_data()
        net = FingerprintNet(federated_data.num_features, federated_data.num_classes)
        params = get_parameters(net)
        _record_initial_param_hash(params)  # For the provenance record (consumes no random numbers)
        self._global_params = [np.copy(p) for p in params]
        self._server_cv = [np.zeros_like(p) for p in params]
        self._initialized = True
        # Return the concatenation [model_params, server_cv]
        combined = params + self._server_cv
        return ndarrays_to_parameters(combined)

    def configure_fit(self, server_round, parameters, client_manager):
        """Distribute the concatenation [model_params, server_cv] to the clients at each round."""
        if not self._initialized:
            ndarrays = parameters_to_ndarrays(parameters)
            n = len(ndarrays) // 2
            self._global_params = [np.copy(p) for p in ndarrays[:n]]
            self._server_cv = [np.copy(p) for p in ndarrays[n:]]
            self._initialized = True

        combined = [np.copy(p) for p in self._global_params] + [np.copy(c) for c in self._server_cv]
        combined_parameters = ndarrays_to_parameters(combined)
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(server_round)

        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=min_num_clients,
        )
        fit_ins = FitIns(combined_parameters, config)
        return [(c, fit_ins) for c in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate [delta_y, delta_c] from the clients and update the global model and the control variate."""
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        combined_all = [
            parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results
        ]
        num_examples_all = [fit_res.num_examples for _, fit_res in results]
        n_combined = len(combined_all[0])
        n_params = n_combined // 2

        # The first half (delta_y) is a simple mean over the clients (Algorithm 1 of the original paper).
        # The paper aggregates both delta_y and delta_c by a uniform mean with 1/|S|, so they are not weighted by the number of samples.
        delta_y_list = [update[:n_params] for update in combined_all]
        S_dy = len(delta_y_list)
        avg_delta_y = [
            sum(client_dy[i] for client_dy in delta_y_list) / S_dy
            for i in range(n_params)
        ]

        # The second half (delta_c) is also a simple mean over the clients (Algorithm 1 of the original paper).
        delta_c_list = [update[n_params:] for update in combined_all]
        S_dc = len(delta_c_list)
        avg_delta_c = [
            sum(client_dc[i] for client_dc in delta_c_list) / S_dc
            for i in range(n_params)
        ]

        # --- Global model update: x <- x + ETA * avg(delta_y) ---
        self._global_params = [
            x + ETA * dy for x, dy in zip(self._global_params, avg_delta_y)
        ]

        # --- Server control variate update: c <- c + (S/N) * avg(delta_c) ---
        S = len(results)        # Number of participating clients
        N = NUM_CLIENTS         # Total number of clients
        cv_multiplier = S / N
        self._server_cv = [
            c + cv_multiplier * dc for c, dc in zip(self._server_cv, avg_delta_c)
        ]

        metrics_aggregated: Dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)

        combined_result = [np.copy(p) for p in self._global_params] + [np.copy(c) for c in self._server_cv]
        return ndarrays_to_parameters(combined_result), metrics_aggregated

    def configure_evaluate(self, server_round, parameters, client_manager):
        """For evaluate: distribute the concatenation of the latest [model_params, server_cv]."""
        combined = [np.copy(p) for p in self._global_params] + [np.copy(c) for c in self._server_cv]
        combined_parameters = ndarrays_to_parameters(combined)
        return super().configure_evaluate(server_round, combined_parameters, client_manager)


# ===========================================================================
# Metrics aggregation
# ===========================================================================
def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    if not metrics:
        return {}
    total_examples = sum(num_examples for num_examples, _ in metrics)
    aggregated: Dict[str, float] = {}
    for num_examples, metric_dict in metrics:
        for key, value in metric_dict.items():
            aggregated[key] = aggregated.get(key, 0.0) + num_examples * float(value)
    for key in aggregated:
        aggregated[key] /= total_examples
    return aggregated


# ===========================================================================
# ScaffoldStrategy with metrics collection
# ===========================================================================
class MetricsCollectingScaffoldStrategy(ScaffoldStrategy):
    """Extends ScaffoldStrategy and collects the metrics of each round"""

    def __init__(self, metrics_collector: Dict[int, Dict[str, float]], **kwargs):
        super().__init__(**kwargs)
        self.metrics_collector = metrics_collector
        self.current_round = 0

    def aggregate_evaluate(self, server_round, results, failures):
        self.current_round = server_round
        aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)

        if aggregated_metrics is not None:
            loss, metrics = aggregated_metrics
            self.metrics_collector[server_round] = {
                "loss": loss if loss is not None else float("nan"),
                "accuracy": metrics.get("accuracy", float("nan")) if metrics else float("nan"),
                "rmse": metrics.get("rmse", float("nan")) if metrics else float("nan"),
                "mae": metrics.get("mae", float("nan")) if metrics else float("nan"),
            }

        return aggregated_metrics


# ===========================================================================
# param-capture evaluate_fn: the parameter list has length 2N, so
# only the first N are sliced out and stored
# ===========================================================================
def _make_param_capture_fn(container: Dict):
    """Factory of an evaluate_fn that stores the parameters of the global model after the aggregation of each round.
    In SCAFFOLD, parameters is the concatenation [model_params(N), server_cv(N)], so
    only the first N are sliced out and stored.
    It only stores them and returns no result of centralized evaluation."""

    def evaluate_fn(
        server_round: int,
        parameters: List[np.ndarray],
        config: Dict[str, float],
    ):
        n_params = len(parameters) // 2
        container["params"] = parameters[:n_params]
        container["round"] = server_round
        return None  # No centralized evaluation

    return evaluate_fn


def _evaluate_final_model(
    parameters: List[np.ndarray],
    federated_data: FederatedData,
) -> Dict[str, float]:
    """Evaluate the final global model on all test data at once and return the accuracy and the RMSE.
    parameters must already contain only the model parameters (the first N, already sliced)."""
    net = FingerprintNet(federated_data.num_features, federated_data.num_classes).to(DEVICE)
    set_parameters(net, parameters)

    testloader = DataLoader(federated_data.test, batch_size=BATCH_SIZE, shuffle=False)
    reg_scaler = {"mean": federated_data.reg_target_mean, "std": federated_data.reg_target_std}

    loss, rmse, mae, accuracy = test(
        net, testloader, reg_scaler, reg_weight=LAMBDA_REG, cls_weight=LAMBDA_CLS,
    )

    return {
        "test_accuracy": accuracy,
        "test_rmse": rmse,
        "test_mae": mae,
        "test_loss": loss,
    }


# ===========================================================================
# Run a single trial
# ===========================================================================
def run_single_trial(
    trial_id: int, random_seed: int,
) -> Tuple[Dict[int, Dict[str, float]], Dict[str, float]]:
    """Run a single trial and return the per-round validation metrics and the final test metrics"""
    global CURRENT_RANDOM_SEED, _FEDERATED_DATA_CACHE, _FEDERATED_DATA_CACHE_SEED, CLIENT_CV_DIR

    # Set the random seed
    CURRENT_RANDOM_SEED = random_seed
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    # Clear the cache and regenerate the data with the new seed (the Dirichlet partition is fixed by PARTITION_SEED; only the train/val/test split depends on the seed)
    _FEDERATED_DATA_CACHE = None
    _FEDERATED_DATA_CACHE_SEED = None

    # Separate and initialize CLIENT_CV_DIR for each trial
    CLIENT_CV_DIR = CLIENT_CV_DIR_BASE / f"trial_{trial_id}"
    if CLIENT_CV_DIR.exists():
        shutil.rmtree(CLIENT_CV_DIR)
    CLIENT_CV_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare the data
    federated_data = get_federated_data()

    print(f"\n{'='*60}")
    print(f"Trial {trial_id + 1}/{TRIAL_TIME} - Random Seed: {random_seed}")
    print(f"{'='*60}")

    TOTAL_CLIENT_TRAIN = sum(len(partition["train"]) for partition in federated_data.clients.values())
    TOTAL_CLIENT_VAL = sum(len(partition["val"]) for partition in federated_data.clients.values())
    print(
        "Prepared Dirichlet-partitioned Tampere fingerprint dataset: "
        f"train={TOTAL_CLIENT_TRAIN}, "
        f"val={TOTAL_CLIENT_VAL}, "
        f"test={len(federated_data.test)}, "
        f"clients={len(federated_data.clients)}"
    )

    # Dictionary for collecting the metrics
    trial_metrics: Dict[int, Dict[str, float]] = {}

    # Container that stores the global model parameters at every round
    param_container: Dict = {"params": None, "round": 0}

    # Create a new strategy (resets _global_params / _server_cv for each trial)
    strategy = MetricsCollectingScaffoldStrategy(
        metrics_collector=trial_metrics,
        evaluate_fn=_make_param_capture_fn(param_container),
        fraction_fit=1.0,
        fraction_evaluate=1.0,  # Federated evaluation on all clients at every round
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    # Create the server and the clients
    def server_fn(context: Context) -> ServerAppComponents:
        config = ServerConfig(num_rounds=NUM_ROUND)
        return ServerAppComponents(strategy=strategy, config=config)

    server = ServerApp(server_fn=server_fn)
    client = ClientApp(client_fn=client_fn)

    backend_config = {"client_resources": {"num_cpus": 1, "num_gpus": 0.0}}
    if DEVICE == "cuda":
        backend_config = {"client_resources": {"num_cpus": 1, "num_gpus": 0.25}}  # The same value (0.25) for all seven methods

    # Run the simulation
    # Avoid a collision of Ray internal ports: metrics_export is assigned at random and can collide with the default port 52365 of dashboard_agent_http,
    # so a port derived from the PID and a dedicated temp directory are given explicitly
    import os as _os

    _ray_pid = _os.getpid()
    backend_config["init_args"] = {
        "_metrics_export_port": 53000 + (_ray_pid % 500) * 10,
        "_temp_dir": f"/tmp/ray_{_ray_pid}",
        "include_dashboard": False,
    }

    run_simulation(
        server_app=server,
        client_app=client,
        num_supernodes=NUM_CLIENTS,
        backend_config=backend_config,
    )

    # --- Evaluate the final global model on all test data at once ---
    if param_container["params"] is None:
        raise RuntimeError("Global model parameters were not captured during simulation.")

    print(f"\nEvaluating final global model (round {param_container['round']}) on full test set...")
    final_test_result = _evaluate_final_model(param_container["params"], federated_data)
    print(
        f"  Test Accuracy: {final_test_result['test_accuracy']:.4f}  |  "
        f"Test RMSE: {final_test_result['test_rmse']:.4f}"
    )

    # Clean up the control variate directory of the trial (prevents accumulation on disk and cumulative I/O)
    if CLIENT_CV_DIR.exists():
        shutil.rmtree(CLIENT_CV_DIR)

    return trial_metrics, final_test_result


# ===========================================================================
# Compute the per-round mean metrics
# ===========================================================================
def calculate_average_metrics(all_trial_metrics: List[Dict[int, Dict[str, float]]]) -> pd.DataFrame:
    """Compute the mean at each round from the per-round validation metrics of all trials"""
    all_rounds = set()
    for trial_metrics in all_trial_metrics:
        all_rounds.update(trial_metrics.keys())
    all_rounds = sorted(all_rounds)

    avg_metrics_data = []
    for round_num in all_rounds:
        round_losses = []
        round_accuracies = []
        round_rmses = []
        round_maes = []

        for trial_metrics in all_trial_metrics:
            if round_num in trial_metrics:
                metrics = trial_metrics[round_num]
                if not math.isnan(metrics["loss"]):
                    round_losses.append(metrics["loss"])
                if not math.isnan(metrics["accuracy"]):
                    round_accuracies.append(metrics["accuracy"])
                if not math.isnan(metrics["rmse"]):
                    round_rmses.append(metrics["rmse"])
                if not math.isnan(metrics["mae"]):
                    round_maes.append(metrics["mae"])

        avg_metrics_data.append({
            "Round": round_num,
            "Avg_Loss": np.mean(round_losses) if round_losses else float("nan"),
            "Avg_Accuracy": np.mean(round_accuracies) if round_accuracies else float("nan"),
            "Avg_RMSE": np.mean(round_rmses) if round_rmses else float("nan"),
            "Avg_MAE": np.mean(round_maes) if round_maes else float("nan"),
            "Num_Trials": len(round_losses),
        })

    return pd.DataFrame(avg_metrics_data)


# ===========================================================================
# RoundMetrics output (same as build_round_metrics_table in the UJIIndoorLoc main-run scripts)
# ===========================================================================
def build_round_metrics_table(
    all_trial_metrics: List[Dict[int, Dict[str, float]]],
    trial_seeds: List[int],
) -> pd.DataFrame:
    """Return the per-seed, per-round validation metrics in long format.
    Used to compute per-seed metrics such as the MASD, which do not commute with averaging over seeds."""
    records: List[Dict[str, float]] = []
    for trial_index, trial_metrics in enumerate(all_trial_metrics):
        seed = trial_seeds[trial_index] if trial_index < len(trial_seeds) else float("nan")
        for round_num in sorted(trial_metrics.keys()):
            metrics = trial_metrics[round_num]
            records.append({
                "Trial": trial_index + 1,
                "Seed": seed,
                "Round": round_num,
                "Loss": metrics.get("loss", float("nan")),
                "Accuracy": metrics.get("accuracy", float("nan")),
                "RMSE": metrics.get("rmse", float("nan")),
                "MAE": metrics.get("mae", float("nan")),
            })
    return pd.DataFrame(
        records, columns=["Trial", "Seed", "Round", "Loss", "Accuracy", "RMSE", "MAE"]
    )


# ===========================================================================
# Provenance record of the run (run ID and a JSON file of metadata)
# It does not take part in training (consumes no random numbers), so the training conditions are unchanged.
# ===========================================================================
_INITIAL_PARAM_SHA256: Dict[int, str] = {}


def _sha256_of_ndarrays(arrays: List[np.ndarray]) -> str:
    h = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        h.update(str(array.dtype).encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def _record_initial_param_hash(arrays: List[np.ndarray]) -> None:
    """Record the hash of the initial global model for each seed (to verify afterwards that it is the same for the seven methods with the same seed and differs between seeds)"""
    _INITIAL_PARAM_SHA256[int(CURRENT_RANDOM_SEED)] = _sha256_of_ndarrays(arrays)


def _sha256_of_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def write_run_meta(run_id: str, started_at: str, trial_seeds: List[int]) -> None:
    """Save the provenance as JSON so that the three output CSV files can later be verified to come from the same run"""
    hyperparameters: Dict[str, object] = {}
    for key, value in globals().items():
        if not key.isupper() or key == "CURRENT_RANDOM_SEED":
            continue
        if isinstance(value, (bool, int, float, str)):
            hyperparameters[key] = value
        elif isinstance(value, Path):
            hyperparameters[key] = str(value)
    meta = {
        "run_id": run_id,
        "script": Path(__file__).name,
        "script_sha256": _sha256_of_file(Path(__file__)),
        "git_commit": _git_commit(),
        "started_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": platform.node(),
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "flwr": str(flwr.__version__),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "hyperparameters": hyperparameters,
        "trial_seeds": trial_seeds,
        "initial_param_sha256": {str(seed): _INITIAL_PARAM_SHA256.get(seed) for seed in trial_seeds},
        "outputs_sha256": {
            path.name: _sha256_of_file(path) for path in (OUTPUT_CSV_PATH, ROUND_CSV_PATH, TEST_CSV_PATH)
        },
    }
    RUN_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Run metadata saved to: {RUN_META_PATH}")


# ===========================================================================
# Main entry point
# ===========================================================================
def main():
    """Run the simulation several times and write the mean metrics to CSV files"""
    # Stop if the values selected by the BO with 16 local epochs have not been entered
    if not isinstance(ETA_L, float) or not isinstance(ETA, float):
        raise ValueError(
            "ETA_L / ETA is not set. Enter the values (float) selected by the BO of SCAFFOLD_tune_E16.py before running."
        )
    # Prevent overwriting existing results
    existing = [p for p in (OUTPUT_CSV_PATH, TEST_CSV_PATH, ROUND_CSV_PATH, RUN_META_PATH) if p.exists()]
    if existing:
        raise FileExistsError(
            "The output file already exists (not overwritten): " + ", ".join(str(p) for p in existing)
        )
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    run_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    print(f"RUN_ID: {run_id}")
    print(f"ROUND_CSV_PATH: {ROUND_CSV_PATH}")
    print(f"RUN_META_PATH: {RUN_META_PATH}")

    print("\n" + "=" * 70)
    print("Multiple Trial Federated Learning Simulation (SCAFFOLD with 16 local epochs / Tampere SAH1)")
    print("=" * 70)
    print(f"TRIAL_TIME: {TRIAL_TIME}")
    print(f"BASE_RANDOM_SEED: {BASE_RANDOM_SEED}")
    print(f"NUM_CLIENTS: {NUM_CLIENTS}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"NUM_ROUND: {NUM_ROUND}")
    print(f"LOCAL_EPOCHS: {LOCAL_EPOCHS}")
    print(f"VAL_RATIO: {VAL_RATIO}")
    print(f"TEST_RATIO: {TEST_RATIO}")
    print(f"ETA_L: {ETA_L}")
    print(f"ETA (server lr): {ETA}")
    print(f"LAMBDA_REG: {LAMBDA_REG}")
    print(f"LAMBDA_CLS: {LAMBDA_CLS}")
    print(f"DIRICHLET_ALPHA: {DIRICHLET_ALPHA}")
    print(f"ZONE_GRID: {ZONE_NX}x{ZONE_NY}")
    print(f"PARTITION_SEED: {PARTITION_SEED}")
    print(f"OUTPUT_CSV_PATH: {OUTPUT_CSV_PATH}")
    print(f"TEST_CSV_PATH: {TEST_CSV_PATH}")
    print("=" * 70 + "\n")

    all_trial_metrics: List[Dict[int, Dict[str, float]]] = []
    all_test_results: List[Dict[str, float]] = []
    trial_seeds: List[int] = []

    for trial_id in range(TRIAL_TIME):
        # Use a different random seed for each trial
        trial_seed = BASE_RANDOM_SEED + trial_id * 100
        trial_seeds.append(trial_seed)
        trial_metrics, test_result = run_single_trial(trial_id, trial_seed)
        all_trial_metrics.append(trial_metrics)
        all_test_results.append(test_result)

        print(f"\nTrial {trial_id + 1} completed. Collected metrics for {len(trial_metrics)} rounds.")

    # ---- Write the per-round means of the validation metrics to a CSV file ----
    print("\n" + "=" * 70)
    print("Calculating Average Val Metrics Across All Trials...")
    print("=" * 70)

    avg_metrics_df = calculate_average_metrics(all_trial_metrics)
    avg_metrics_df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"\nPer-round average val metrics saved to: {OUTPUT_CSV_PATH}")

    # ---- Write the per-seed, per-round validation metrics to a CSV file (same format as the UJIIndoorLoc scripts) ----
    round_metrics_df = build_round_metrics_table(all_trial_metrics, trial_seeds)
    round_metrics_df.to_csv(ROUND_CSV_PATH, index=False)
    print(f"Per-seed per-round val metrics saved to: {ROUND_CSV_PATH}")

    # ---- Aggregate the final test metrics (mean +- standard deviation) ----
    test_accuracies = [r["test_accuracy"] for r in all_test_results]
    test_rmses = [r["test_rmse"] for r in all_test_results]
    test_maes = [r["test_mae"] for r in all_test_results]
    test_losses = [r["test_loss"] for r in all_test_results]

    # Write the final test results of each trial to a CSV file (the seed values are not written)
    test_summary_df = pd.DataFrame({
        "Trial": list(range(1, TRIAL_TIME + 1)),
        "Test_Accuracy": test_accuracies,
        "Test_RMSE": test_rmses,
        "Test_MAE": test_maes,
        "Test_Loss": test_losses,
    })
    # Append the mean over all trials as the last row
    average_row = pd.DataFrame({
        "Trial": ["Average"],
        "Test_Accuracy": [float(np.mean(test_accuracies))],
        "Test_RMSE": [float(np.mean(test_rmses))],
        "Test_MAE": [float(np.mean(test_maes))],
        "Test_Loss": [float(np.mean(test_losses))],
    })
    test_summary_df = pd.concat([test_summary_df, average_row], ignore_index=True)
    test_summary_df.to_csv(TEST_CSV_PATH, index=False)
    print(f"Per-trial test results saved to: {TEST_CSV_PATH}")
    write_run_meta(run_id, run_started_at, trial_seeds)

    # ---- Print a summary of the results ----
    print("\n" + "=" * 70)
    print("Final Summary")
    print("=" * 70)

    # Per-round validation metrics (final round)
    if not avg_metrics_df.empty:
        last_row = avg_metrics_df.iloc[-1]
        print(f"\n[Per-Round Val Metrics - Last Round {int(last_row['Round'])}]")
        print(f"  Avg Loss:     {last_row['Avg_Loss']:.4f}")
        print(f"  Avg Accuracy: {last_row['Avg_Accuracy']:.4f}")
        print(f"  Avg RMSE:     {last_row['Avg_RMSE']:.4f}")
        print(f"  Avg MAE:      {last_row['Avg_MAE']:.4f}")

    # Final test metrics (mean +- standard deviation)
    acc_mean, acc_std = float(np.mean(test_accuracies)), float(np.std(test_accuracies))
    rmse_mean, rmse_std = float(np.mean(test_rmses)), float(np.std(test_rmses))
    mae_mean, mae_std = float(np.mean(test_maes)), float(np.std(test_maes))
    loss_mean, loss_std = float(np.mean(test_losses)), float(np.std(test_losses))

    print(f"\n[Final Test Metrics - {TRIAL_TIME} Trials (mean ± std)]")
    print(f"  Accuracy: {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"  RMSE:     {rmse_mean:.4f} ± {rmse_std:.4f}")
    print(f"  MAE:      {mae_mean:.4f} ± {mae_std:.4f}")
    print(f"  Loss:     {loss_mean:.4f} ± {loss_std:.4f}")

    print("\n" + "=" * 70)
    print("All trials completed successfully!")
    print("=" * 70)

    # Clean up the base directory
    if CLIENT_CV_DIR_BASE.exists() and not any(CLIENT_CV_DIR_BASE.iterdir()):
        shutil.rmtree(CLIENT_CV_DIR_BASE)


if __name__ == "__main__":
    main()