from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import math
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import flwr
from flwr.client import Client, ClientApp, NumPyClient
from flwr.common import Context, Metrics, EvaluateRes, Scalar, ndarrays_to_parameters, Parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedYogi
from flwr.simulation import run_simulation

# Import Optuna
import optuna
from optuna.samplers import TPESampler

# Constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on {DEVICE}")
print(f"Flower {flwr.__version__} / PyTorch {torch.__version__}")

### Hyperparameter settings
NUM_CLIENTS = 18  # Number of clients in the federated learning
BATCH_SIZE = 64   # Mini-batch size of each client
NUM_ROUND = 100  # Number of communication rounds
VAL_RATIO = 0.2  # Fraction of each client's data assigned to validation
TEST_RATIO = 0.2  # Fraction of each user's data assigned to the test set
RANDOM_SEED = 810  # Fixed random seed
FINGERPRINT_PATH = Path(__file__).parent.parent.parent / "data" / "uji" / "trainingData.csv"
MISSING_SIGNAL_VALUE = 100
MISSING_SIGNAL_FILL = -110.0
LAMBDA_REG = 2.0
LAMBDA_CLS = 1.0

# Bayesian optimization settings
NUM_TRIALS = 600  # Number of Optuna trials

# Fix the random seed
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# FingerprintDataset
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


# FederatedData
@dataclass
class FederatedData:
    clients: Dict[int, Dict[str, FingerprintDataset]]
    test: FingerprintDataset
    num_features: int
    num_classes: int
    reg_target_mean: torch.Tensor
    reg_target_std: torch.Tensor
    class_mapping: torch.Tensor
    client_user_ids: Dict[int, int]


def _find_column_name(df: pd.DataFrame, target: str) -> str:
    for column in df.columns:
        if column.upper() == target.upper():
            return column
    raise KeyError(f"Column '{target}' not found in dataset")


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


def prepare_federated_data(num_clients: int, seed: int) -> FederatedData:
    if not FINGERPRINT_PATH.exists():
        raise FileNotFoundError(f"Fingerprint dataset not found at {FINGERPRINT_PATH}")
    df = pd.read_csv(FINGERPRINT_PATH)

    wap_columns = sorted([column for column in df.columns if column.upper().startswith("WAP")])
    if not wap_columns:
        raise ValueError("No WAP columns found in the provided dataset")

    features_np = df[wap_columns].to_numpy(dtype=np.float32, copy=True)
    features_np[features_np == MISSING_SIGNAL_VALUE] = MISSING_SIGNAL_FILL
    feature_mean = features_np.mean(axis=0)
    feature_std = features_np.std(axis=0)
    feature_std[feature_std == 0] = 1.0
    features_std = (features_np - feature_mean) / feature_std

    longitude_col = _find_column_name(df, "LONGITUDE")
    latitude_col = _find_column_name(df, "LATITUDE")
    reg_targets_np = df[[longitude_col, latitude_col]].to_numpy(dtype=np.float32, copy=True)
    reg_mean = reg_targets_np.mean(axis=0)
    reg_std = reg_targets_np.std(axis=0)
    reg_std[reg_std == 0] = 1.0
    reg_targets_std = (reg_targets_np - reg_mean) / reg_std

    building_col = _find_column_name(df, "BUILDINGID")
    floor_col = _find_column_name(df, "FLOOR")
    building = df[building_col].to_numpy(dtype=np.int64, copy=True)
    floor = df[floor_col].to_numpy(dtype=np.int64, copy=True)
    combined_labels_bf = building * 10 + floor
    class_codes_bf, class_indices_bf = np.unique(combined_labels_bf, return_inverse=True)
    cls_targets_np = class_indices_bf.astype(np.int64)

    user_col = _find_column_name(df, "USERID")
    user_ids_np = df[user_col].to_numpy(dtype=np.int64, copy=True)

    features_tensor = torch.from_numpy(features_std.astype(np.float32))
    reg_targets_tensor = torch.from_numpy(reg_targets_std.astype(np.float32))
    cls_targets_tensor = torch.from_numpy(cls_targets_np)
    class_mapping_tensor = torch.from_numpy(class_codes_bf.astype(np.int64))
    reg_mean_tensor = torch.from_numpy(reg_mean.astype(np.float32))
    reg_std_tensor = torch.from_numpy(reg_std.astype(np.float32))

    unique_users_all = sorted(np.unique(user_ids_np))
    candidate_users = [uid for uid in unique_users_all if uid != 0]
    if len(candidate_users) < num_clients:
        candidate_users = unique_users_all.copy()
    if len(candidate_users) < num_clients:
        raise ValueError(
            f"Not enough distinct USERID entries ({len(candidate_users)}) to assign {num_clients} clients."
        )
    selected_users = candidate_users[:num_clients]
    client_user_ids = {client_id: user_id for client_id, user_id in enumerate(selected_users)}
    remaining_users = [uid for uid in unique_users_all if uid not in selected_users]

    clients: Dict[int, Dict[str, FingerprintDataset]] = {}
    test_indices_list: List[np.ndarray] = []

    for client_id, user_id in client_user_ids.items():
        user_indices = np.where(user_ids_np == user_id)[0]
        if user_indices.size == 0:
            raise ValueError(f"No samples found for USERID {user_id}")
        train_indices_user, test_indices_user = _stratified_split(
            user_indices, cls_targets_np, TEST_RATIO, seed + int(user_id)
        )
        if test_indices_user.size > 0:
            test_indices_list.append(test_indices_user)
        train_indices_user, val_indices_user = _stratified_train_val_split(
            train_indices_user, cls_targets_np, VAL_RATIO, seed + 10_000 + int(user_id)
        )
        clients[client_id] = {
            "train": _make_dataset(train_indices_user, features_tensor, reg_targets_tensor, cls_targets_tensor),
            "val": _make_dataset(val_indices_user, features_tensor, reg_targets_tensor, cls_targets_tensor),
        }

    for user_id in remaining_users:
        user_indices = np.where(user_ids_np == user_id)[0]
        if user_indices.size > 0:
            test_indices_list.append(user_indices)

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
        num_classes=int(class_codes_bf.shape[0]),
        reg_target_mean=reg_mean_tensor,
        reg_target_std=reg_std_tensor,
        class_mapping=class_mapping_tensor,
        client_user_ids=client_user_ids,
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
    "Prepared user-partitioned federated fingerprint dataset: "
    f"train={TOTAL_CLIENT_TRAIN}, "
    f"val={TOTAL_CLIENT_VAL}, "
    f"test={len(FEDERATED_DATA.test)}, "
    f"clients={len(FEDERATED_DATA.clients)}"
)
print("Client to USERID mapping:")
for client_id, user_id in FEDERATED_DATA.client_user_ids.items():
    print(f"  client {client_id}: USERID {user_id}")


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
_FED_DATA = get_federated_data()
_initial_model = FingerprintNet(_FED_DATA.num_features, _FED_DATA.num_classes)
INITIAL_PARAMETERS = ndarrays_to_parameters([val.cpu().numpy() for _, val in _initial_model.state_dict().items()])
del _initial_model
del _FED_DATA


def train(
    net: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    eta_l: float,
    reg_weight: float = LAMBDA_REG,
    cls_weight: float = LAMBDA_CLS,
    verbose: bool = False,
) -> None:
    optimizer = torch.optim.SGD(net.parameters(), lr=eta_l)
    mse_loss = nn.MSELoss(reduction="sum")
    ce_loss = nn.CrossEntropyLoss(reduction="sum")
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
            loss = (reg_weight * reg_component + cls_weight * cls_component) / features.size(0)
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
    ) -> None:
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.reg_scaler = {key: value.clone().detach() for key, value in reg_scaler.items()}
        self.eta_l = float(eta_l)
        self.default_local_epochs = int(local_epochs)

    def get_parameters(self, config):
        return get_parameters(self.net)

    def fit(self, parameters, config):
        set_parameters(self.net, parameters)
        local_epochs = self.default_local_epochs
        if config and "local_epochs" in config:
            local_epochs = int(config["local_epochs"])
        train(
            self.net,
            self.trainloader,
            epochs=local_epochs,
            eta_l=self.eta_l,
            reg_weight=LAMBDA_REG,
            cls_weight=LAMBDA_CLS,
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


def make_client_app(batch_size: int, eta_l: float, local_epochs: int) -> ClientApp:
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


class FedYogiHistory(FedYogi):
    """
    Custom strategy that inherits from FedYogi and stores the aggregated loss of each round in a list
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_history: List[float] = [] # List that stores the loss
        self.rmse_history: List[float] = []  # List that stores the RMSE

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]], # Uses ClientProxy
        failures: List[Tuple[ClientProxy, EvaluateRes] | BaseException],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        
        # Call the aggregation of the parent class (FedYogi)
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(
            server_round, results, failures
        )
        
        # Append the aggregated loss to the list if it is not None
        if aggregated_loss is not None:
            self.loss_history.append(aggregated_loss)
        # If the aggregated metrics contain rmse, store its history as well
        if aggregated_metrics and "rmse" in aggregated_metrics:
            try:
                self.rmse_history.append(float(aggregated_metrics["rmse"]))
            except Exception:
                pass
             
        return aggregated_loss, aggregated_metrics


# Return the server app and the strategy object that holds the history
def make_server_app(num_rounds: int, initial_parameters: Parameters, eta: float, beta_1: float, beta_2: float, tau: float) -> Tuple[ServerApp, FedYogiHistory]:
    
    # Use FedYogiHistory
    strategy = FedYogiHistory(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=initial_parameters, # Required for FedYogi
        eta=eta,
        eta_l=0.0316, # Default value of the client learning rate
        beta_1=beta_1,
        beta_2=beta_2,
        tau=tau,
    )

    def server_fn(context: Context) -> ServerAppComponents:
        config = ServerConfig(num_rounds=num_rounds)
        return ServerAppComponents(strategy=strategy, config=config)

    # Return both the ServerApp and the strategy instance
    return ServerApp(server_fn=server_fn), strategy


BACKEND_CONFIG = {"client_resources": {"num_cpus": 1, "num_gpus": 0.0}}
if DEVICE == "cuda":
    BACKEND_CONFIG = {"client_resources": {"num_cpus": 1, "num_gpus": 1.0}}


def run_single_simulation(eta_l: float, local_epochs: int, eta: float, beta_1: float, beta_2: float, tau: float, num_rounds: int = NUM_ROUND, batch_size: int = BATCH_SIZE) -> Tuple[float, float, float, float]:
    print("-------------------------------------------------")
    print(
        f"Running simulation with parameters: "
        f"eta_l={eta_l:.4f}, local_epochs={local_epochs}, "
        f"eta={eta:.4f}, beta_1={beta_1:.4f}, beta_2={beta_2:.4f}, tau={tau:.2e}, "
        f"num_rounds={num_rounds}, batch_size={batch_size}"
    )
    client_app = make_client_app(batch_size=batch_size, eta_l=eta_l, local_epochs=local_epochs)
    
    initial_parameters = INITIAL_PARAMETERS

    # Receive the server app and the strategy object that holds the history
    server_app, history_strategy = make_server_app(num_rounds=num_rounds, initial_parameters=initial_parameters, eta=eta, beta_1=beta_1, beta_2=beta_2, tau=tau)

    BACKEND_CONFIG["init_args"] = {
        "_metrics_export_port": 53000 + (os.getpid() % 1000),
        "_temp_dir": f"/tmp/ray_{os.getpid()}",
        "include_dashboard": False,
    }

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=NUM_CLIENTS,
        backend_config=BACKEND_CONFIG,
    )

    # Take the history (lists of loss / RMSE) from the strategy object instead of the History object
    losses = history_strategy.loss_history
    rmses = getattr(history_strategy, "rmse_history", [])

    loss_mean = float('inf')
    loss_std = float('inf')
    rmse_mean = float('inf')
    rmse_std = float('inf')

    print(f"--- Results for eta_l={eta_l:.4f}, local_epochs={local_epochs}, eta={eta:.4f}, beta_1={beta_1:.4f}, beta_2={beta_2:.4f}, tau={tau:.2e} ---")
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
    
    # Return the computed mean and standard deviation
    return loss_mean, loss_std, rmse_mean, rmse_std


def run_bayesian_optimization() -> None:
    print("\n\n\n")
    print("Bayesian Optimization configuration (non-IID FedYogi with USERID partitioning)")
    print("-------------------------------------------------")
    print(f"NUM_CLIENTS (fixed): {NUM_CLIENTS}")
    print(f"BATCH_SIZE (fixed): {BATCH_SIZE}")
    print(f"NUM_ROUND (fixed): {NUM_ROUND}")
    print(f"NUM_TRIALS: {NUM_TRIALS}")
    print(f"VAL_RATIO: {VAL_RATIO}")
    print(f"TEST_RATIO: {TEST_RATIO}")
    print(f"LAMBDA_REG: {LAMBDA_REG}")
    print(f"LAMBDA_CLS: {LAMBDA_CLS}")
    print("-------------------------------------------------\n\n\n")

    # Optuna objective function
    def objective(trial: optuna.Trial) -> float:
        # Definition of the search space
        eta = trial.suggest_float("eta", 0.001, 0.03, log=True)
        eta_l = trial.suggest_float("eta_l", 0.001, 0.05, log=True)
        local_epochs = trial.suggest_int("local_epochs", 1, 12)
        beta_1 = trial.suggest_float("beta_1", 0.35, 0.75)
        beta_2 = trial.suggest_float("beta_2", 0.85, 0.99)
        tau = trial.suggest_float("tau", 1e-05, 0.001, log=True)

        print(f"\nTrial {trial.number + 1}/{NUM_TRIALS}: eta_l={eta_l:.5f}, local_epochs={local_epochs}, eta={eta:.5f}, beta_1={beta_1:.5f}, beta_2={beta_2:.5f}, tau={tau:.2e}")

        # Run the simulation
        loss_mean, loss_std, rmse_mean, rmse_std = run_single_simulation(
            eta_l=eta_l,
            local_epochs=local_epochs,
            eta=eta,
            beta_1=beta_1,
            beta_2=beta_2,
            tau=tau,
            num_rounds=NUM_ROUND,
            batch_size=BATCH_SIZE,
        )

        # Also store the other metrics as user attributes
        trial.set_user_attr("loss_mean", loss_mean)
        trial.set_user_attr("loss_std", loss_std)
        trial.set_user_attr("rmse_mean", rmse_mean)
        trial.set_user_attr("rmse_std", rmse_std)

        # The objective is to minimize the sum of the mean and the standard deviation of the loss
        # A diverged trial (NaN/inf) is given a large finite penalty so that TPE learns that the region is bad
        if not (np.isfinite(loss_mean) and np.isfinite(loss_std)):
            return 1e9

        return 1.0 * loss_mean + 1.0 * loss_std

    # Optimization (the number of random startup trials is given explicitly)
    sampler = TPESampler(n_startup_trials=round(0.1 * NUM_TRIALS), seed=RANDOM_SEED, multivariate=True, group=True)  # Multivariate TPE
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=NUM_TRIALS)

    print("\n=================================================")
    print("Bayesian Optimization Complete")
    print("=================================================")
    print(f"Best Trial: {study.best_trial.number}")
    print(f"Best Objective Value: {study.best_value:.6f}")
    print(f"Best Params: {study.best_params}")
    print("=================================================")

    # Save the results
    df = study.trials_dataframe()
    # Tidy up the column names (user_attrs etc.)
    rename_map = {
        "number": "trial",

        "value": "objective_value",
        "params_eta_l": "eta_l",
        "params_local_epochs": "local_epochs",
        "params_eta": "eta",
        "params_beta_1": "beta_1",
        "params_beta_2": "beta_2",
        "params_tau": "tau",
        "user_attrs_loss_mean": "loss_mean",
        "user_attrs_loss_std": "loss_std",
        "user_attrs_rmse_mean": "rmse_mean",
        "user_attrs_rmse_std": "rmse_std",
    }
    # Extract and rename only the required columns
    cols_to_keep = [c for c in rename_map.keys() if c in df.columns]
    df_result = df[cols_to_keep].rename(columns=rename_map)
    
    # Sort (ascending objective value)
    df_result = df_result.sort_values("objective_value")

    output_file = Path(__file__).parent.parent.parent / "FedYogi_tune_uji_BayesianOptimization.csv"
    df_result.to_csv(output_file, index=False)
    print(f"\nDetailed results saved to {output_file}")
    
    # Also print the top five trials to the console
    print("\nTop 5 Trials:")
    print(df_result.head(5).to_string(index=False))


if __name__ == "__main__":
    run_bayesian_optimization()
