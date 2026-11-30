from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import flwr
from flwr.client import Client, ClientApp, NumPyClient
from flwr.common import Context, Metrics, EvaluateRes, Scalar, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedProx
from flwr.simulation import run_simulation

# Import Optuna
import optuna
from optuna.samplers import TPESampler


# Constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on {DEVICE}")
print(f"Flower {flwr.__version__} / PyTorch {torch.__version__}")

### Hyperparameter settings (FedProx, tuning on SAH1)
NUM_CLIENTS = 18
BATCH_SIZE = 64
NUM_ROUND = 100
VAL_RATIO = 0.2
TEST_RATIO = 0.2
RANDOM_SEED = 810
LAMBDA_REG = 2.0
LAMBDA_CLS = 1.0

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

# Bayesian optimization settings
NUM_TRIALS = 560  # Number of Optuna trials
LOCAL_EPOCHS = 8  # Fixed for all seven methods (not tuned)

# Fix the random seed
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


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


def get_federated_data() -> FederatedData:
    global _FEDERATED_DATA_CACHE
    if _FEDERATED_DATA_CACHE is None or len(_FEDERATED_DATA_CACHE.clients) != NUM_CLIENTS:
        _FEDERATED_DATA_CACHE = prepare_federated_data(NUM_CLIENTS, RANDOM_SEED)
    return _FEDERATED_DATA_CACHE


FEDERATED_DATA = get_federated_data()
TOTAL_CLIENT_TRAIN = sum(len(partition["train"]) for partition in FEDERATED_DATA.clients.values())
TOTAL_CLIENT_VAL = sum(len(partition["val"]) for partition in FEDERATED_DATA.clients.values())
print(
    "Prepared Dirichlet-partitioned Tampere fingerprint dataset (FedProx Bayesian Opt): "
    f"train={TOTAL_CLIENT_TRAIN}, "
    f"val={TOTAL_CLIENT_VAL}, "
    f"test={len(FEDERATED_DATA.test)}, "
    f"clients={len(FEDERATED_DATA.clients)}, "
    f"features={FEDERATED_DATA.num_features}, "
    f"classes={FEDERATED_DATA.num_classes}"
)
print("Client sizes (Dirichlet pseudo-users):")
for client_id, size in sorted(FEDERATED_DATA.client_sizes.items()):
    print(f"  client {client_id}: size {size}")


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


# Initial parameters (fixed and shared by all trials, for the reproducibility of the BO)
_initial_model = FingerprintNet(FEDERATED_DATA.num_features, FEDERATED_DATA.num_classes)
INITIAL_PARAMETERS = ndarrays_to_parameters([val.cpu().numpy() for _, val in _initial_model.state_dict().items()])
del _initial_model


def train(
    net: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    eta_l: float,
    reg_weight: float = LAMBDA_REG,
    cls_weight: float = LAMBDA_CLS,
    global_params: Optional[List[torch.Tensor]] = None,
    proximal_mu: float = 0.0,
    verbose: bool = False,
) -> None:
    optimizer = torch.optim.SGD(net.parameters(), lr=eta_l)
    mse_loss = nn.MSELoss(reduction="sum")
    ce_loss = nn.CrossEntropyLoss(reduction="sum")
    reference_params = global_params
    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        total_examples = 0
        for batch in trainloader:
            features = batch["features"].to(DEVICE)
            reg_target = batch["reg_target"].to(DEVICE)
            cls_target = batch["cls_target"].to(DEVICE)
            optimizer.zero_grad()
            reg_pred, cls_logits = net(features)
            reg_component = mse_loss(reg_pred, reg_target)
            cls_component = ce_loss(cls_logits, cls_target)
            # reduction="sum" divided by the number of samples, so that train and test are normalized in the same way
            loss = (reg_weight * reg_component + cls_weight * cls_component) / features.size(0)
            # FedProx proximal term: (mu/2) * ||w - w_global||^2
            if reference_params is not None and proximal_mu > 0.0:
                proximal_term = torch.zeros(1, device=DEVICE, dtype=loss.dtype)
                for local_weights, global_weights in zip(net.parameters(), reference_params):
                    proximal_term += torch.sum((local_weights - global_weights) ** 2)
                loss = loss + (proximal_mu / 2.0) * proximal_term
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)
            total_examples += features.size(0)
        if verbose and total_examples > 0:
            epoch_loss = running_loss / total_examples
            print(f"Epoch {epoch + 1}: train loss {epoch_loss:.4f}")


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


def set_parameters(net: nn.Module, parameters: List[np.ndarray]) -> None:
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def get_parameters(net: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


class FlowerClient(NumPyClient):
    def __init__(
        self,
        net: nn.Module,
        trainloader: DataLoader,
        valloader: DataLoader,
        reg_scaler: Dict[str, torch.Tensor],
        eta_l: float,
        local_epochs: int,
        proximal_mu: float,
    ) -> None:
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.reg_scaler = {key: value.clone().detach() for key, value in reg_scaler.items()}
        self.default_eta_l = float(eta_l)
        self.default_local_epochs = int(local_epochs)
        self.default_proximal_mu = float(proximal_mu)

    def get_parameters(self, config):
        return get_parameters(self.net)

    def fit(self, parameters, config):
        set_parameters(self.net, parameters)
        local_epochs = self.default_local_epochs
        proximal_mu = self.default_proximal_mu
        eta_l = self.default_eta_l
        if config:
            if "local_epochs" in config:
                local_epochs = int(config["local_epochs"])
            if "proximal_mu" in config:
                proximal_mu = float(config["proximal_mu"])
            if "eta_l" in config:
                eta_l = float(config["eta_l"])
        global_params = [param.detach().clone().to(DEVICE) for param in self.net.parameters()]
        train(
            self.net,
            self.trainloader,
            epochs=local_epochs,
            eta_l=eta_l,
            reg_weight=LAMBDA_REG,
            cls_weight=LAMBDA_CLS,
            global_params=global_params,
            proximal_mu=proximal_mu,
        )
        return get_parameters(self.net), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(self.net, parameters)
        loss, rmse, mae, accuracy = test(
            self.net,
            self.valloader,
            self.reg_scaler,
            reg_weight=LAMBDA_REG,
            cls_weight=LAMBDA_CLS,
        )
        metrics = {"rmse": rmse, "mae": mae, "accuracy": accuracy}
        return float(loss), len(self.valloader.dataset), metrics


def load_datasets(partition_id: int, batch_size: int = BATCH_SIZE) -> Tuple[DataLoader, DataLoader, DataLoader]:
    federated_data = get_federated_data()
    if partition_id not in federated_data.clients:
        raise KeyError(f"Partition id {partition_id} not found")
    trainloader = DataLoader(federated_data.clients[partition_id]["train"], batch_size=batch_size, shuffle=True)
    valloader = DataLoader(federated_data.clients[partition_id]["val"], batch_size=batch_size, shuffle=False)
    testloader = DataLoader(federated_data.test, batch_size=batch_size, shuffle=False)
    return trainloader, valloader, testloader


def make_client_app(batch_size: int, eta_l: float, local_epochs: int, proximal_mu: float) -> ClientApp:
    def client_fn(context: Context) -> Client:
        federated_data = get_federated_data()
        partition_id = context.node_config["partition-id"]
        trainloader, valloader, _ = load_datasets(partition_id=partition_id, batch_size=batch_size)
        net = FingerprintNet(federated_data.num_features, federated_data.num_classes).to(DEVICE)
        reg_scaler = {"mean": federated_data.reg_target_mean, "std": federated_data.reg_target_std}
        return FlowerClient(
            net,
            trainloader,
            valloader,
            reg_scaler,
            eta_l=eta_l,
            local_epochs=local_epochs,
            proximal_mu=proximal_mu,
        ).to_client()

    return ClientApp(client_fn=client_fn)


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


class FedProxHistory(FedProx):
    """Custom strategy that inherits from FedProx and stores the aggregated loss / RMSE of each round"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_history: List[float] = []
        self.rmse_history: List[float] = []

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Tuple[ClientProxy, EvaluateRes] | BaseException],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)
        if aggregated_loss is not None:
            self.loss_history.append(aggregated_loss)
        if aggregated_metrics and "rmse" in aggregated_metrics:
            try:
                self.rmse_history.append(float(aggregated_metrics["rmse"]))
            except Exception:
                pass
        return aggregated_loss, aggregated_metrics


def make_server_app(num_rounds: int, proximal_mu: float) -> Tuple[ServerApp, FedProxHistory]:
    strategy = FedProxHistory(
        fraction_fit=1.0,
        fraction_evaluate=1.0,  # Federated evaluation on all clients at every round
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=INITIAL_PARAMETERS,  # Fixed initial values
        proximal_mu=proximal_mu,
    )

    def server_fn(context: Context) -> ServerAppComponents:
        config = ServerConfig(num_rounds=num_rounds)
        return ServerAppComponents(strategy=strategy, config=config)

    return ServerApp(server_fn=server_fn), strategy


BACKEND_CONFIG = {"client_resources": {"num_cpus": 1, "num_gpus": 0.0}}
if DEVICE == "cuda":
    BACKEND_CONFIG = {"client_resources": {"num_cpus": 1, "num_gpus": 0.25}}  # The same value (0.25) for all seven methods


def run_single_simulation(proximal_mu: float, eta_l: float, local_epochs: int, num_rounds: int = NUM_ROUND, batch_size: int = BATCH_SIZE) -> Tuple[float, float, float, float]:
    print("-------------------------------------------------")
    print(
        f"Running simulation with parameters: "
        f"proximal_mu={proximal_mu:.5f}, eta_l={eta_l:.4f}, local_epochs={local_epochs}, num_rounds={num_rounds}, batch_size={batch_size}"
    )
    client_app = make_client_app(batch_size=batch_size, eta_l=eta_l, local_epochs=local_epochs, proximal_mu=proximal_mu)
    server_app, history_strategy = make_server_app(num_rounds=num_rounds, proximal_mu=proximal_mu)

    # Avoid a collision of Ray internal ports: metrics_export is assigned at random and can collide with the default port 52365 of dashboard_agent_http,
    # so a port derived from the PID and a dedicated temp directory are given explicitly
    import os as _os

    _ray_pid = _os.getpid()
    BACKEND_CONFIG["init_args"] = {
        "_metrics_export_port": 53000 + (_ray_pid % 500) * 10,
        "_temp_dir": f"/tmp/ray_{_ray_pid}",
        "include_dashboard": False,
    }

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=NUM_CLIENTS,
        backend_config=BACKEND_CONFIG,
    )

    losses = history_strategy.loss_history
    rmses = getattr(history_strategy, "rmse_history", [])

    loss_mean = float('inf')
    loss_std = float('inf')
    rmse_mean = float('inf')
    rmse_std = float('inf')

    print(f"--- Results for proximal_mu={proximal_mu:.5f}, eta_l={eta_l:.4f}, local_epochs={local_epochs} ---")
    if losses:
        loss_mean = np.mean(losses)
        loss_std = np.std(losses)
        print(f"  Rounds evaluated (loss): {len(losses)}")
        print(f"  Average Loss: {loss_mean:.4f}")
        print(f"  Std of Loss: {loss_std:.4f}")
    else:
        print("  No evaluation losses were recorded in history.")
    if rmses:
        rmse_mean = np.mean(rmses)
        rmse_std = np.std(rmses)
        print(f"  Rounds evaluated (rmse): {len(rmses)}")
        print(f"  Average RMSE: {rmse_mean:.4f}")
        print(f"  Std of RMSE: {rmse_std:.4f}")
    else:
        print("  No evaluation rmse values were recorded in history.")

    print("-------------------------------------------------")

    return loss_mean, loss_std, rmse_mean, rmse_std


OUTPUT_CSV_PATH = Path(__file__).parent.parent.parent / "results" / "FedProx_tune_sah1_BayesianOptimization.csv"


def _sanitize_metric(value: float) -> float:
    """NaN guard: if NaN appears on divergence, round it to inf so that Optuna (TPESampler) does not fail."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("inf")
    if math.isnan(value):
        return float("inf")
    return value


def run_bayesian_optimization() -> None:
    print("\n\n\n")
    print("Bayesian Optimization configuration (non-IID FedProx with Dirichlet zone partitioning, Tampere SAH1)")
    print("-------------------------------------------------")
    print(f"NUM_CLIENTS (fixed): {NUM_CLIENTS}")
    print(f"BATCH_SIZE (fixed): {BATCH_SIZE}")
    print(f"NUM_ROUND (fixed): {NUM_ROUND}")
    print(f"NUM_TRIALS: {NUM_TRIALS}")
    print(f"DIRICHLET_ALPHA: {DIRICHLET_ALPHA}")
    print(f"ZONE_GRID: {ZONE_NX}x{ZONE_NY}")
    print(f"PARTITION_SEED: {PARTITION_SEED}")
    print("-------------------------------------------------\n\n\n")

    def objective(trial: optuna.Trial) -> float:
        # Search space
        eta_l = trial.suggest_float("eta_l", 0.0025, 0.12, log=True)
        local_epochs = LOCAL_EPOCHS
        # mu is chosen from the same discrete set {0.001, 0.01, 0.1, 1} as in the original paper (Li et al., FedProx, MLSys 2020).
        proximal_mu = trial.suggest_categorical("proximal_mu", [0.001, 0.01, 0.1, 1.0])

        print(f"\nTrial {trial.number + 1}/{NUM_TRIALS}: eta_l={eta_l:.5f}, local_epochs={local_epochs}, proximal_mu={proximal_mu:.5f}")

        loss_mean, loss_std, rmse_mean, rmse_std = run_single_simulation(
            proximal_mu=proximal_mu,
            eta_l=eta_l,
            local_epochs=local_epochs,
            num_rounds=NUM_ROUND,
            batch_size=BATCH_SIZE,
        )

        loss_mean = _sanitize_metric(loss_mean)
        loss_std = _sanitize_metric(loss_std)
        rmse_mean = _sanitize_metric(rmse_mean)
        rmse_std = _sanitize_metric(rmse_std)

        trial.set_user_attr("local_epochs", local_epochs)
        trial.set_user_attr("loss_mean", loss_mean)
        trial.set_user_attr("loss_std", loss_std)
        trial.set_user_attr("rmse_mean", rmse_mean)
        trial.set_user_attr("rmse_std", rmse_std)

        # The objective is to minimize the sum of the mean and the standard deviation of the loss
        # A diverged trial (NaN/inf) is given a large finite penalty so that TPE learns that the region is bad
        if not (np.isfinite(loss_mean) and np.isfinite(loss_std)):
            return 1e9

        return 1.0 * loss_mean + 1.0 * loss_std

    # startup = round(0.1 * N) = round(0.1 * 560) = 56 (10% of the total number of trials)
    # Univariate TPE.
    sampler = TPESampler(n_startup_trials=round(0.1 * NUM_TRIALS), seed=RANDOM_SEED, multivariate=False)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=NUM_TRIALS)

    print("\n=================================================")
    print("Bayesian Optimization Complete")
    print("=================================================")
    print(f"Best Trial: {study.best_trial.number}")
    print(f"Best Objective Value: {study.best_value:.6f}")
    print(f"Best Params: {study.best_params}")
    print("=================================================")

    df = study.trials_dataframe()
    rename_map = {
        "number": "trial",
        "value": "objective_value",
        "params_eta_l": "eta_l",
        "user_attrs_local_epochs": "local_epochs",
        "params_proximal_mu": "proximal_mu",
        "user_attrs_loss_mean": "loss_mean",
        "user_attrs_loss_std": "loss_std",
        "user_attrs_rmse_mean": "rmse_mean",
        "user_attrs_rmse_std": "rmse_std",
    }
    cols_to_keep = [c for c in rename_map.keys() if c in df.columns]
    df_result = df[cols_to_keep].rename(columns=rename_map)
    df_result = df_result.sort_values("objective_value")

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_result.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"\nDetailed results saved to {OUTPUT_CSV_PATH}")

    print("\nTop 5 Trials:")
    print(df_result.head(5).to_string(index=False))


if __name__ == "__main__":
    run_bayesian_optimization()