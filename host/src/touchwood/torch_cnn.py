"""Train the tap-localisation CNN on prepared signal windows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from math import log

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

CNN_BATCH_SIZE = 16
CNN_EPOCHS = 100
CNN_PATIENCE = 15
AUDIO_EMBEDDING = 32
IMU_EMBEDDING = 16
AUXILIARY_LOSS_WEIGHT = 0.3
HEAD_EPOCHS = 50
HEAD_LEARNING_RATE = 0.001

Inputs = dict[str, np.ndarray]
Augmentation = Callable[[np.ndarray, np.random.Generator], Inputs]
ZoneMap = np.ndarray | Mapping[int, int]


@dataclass
class Distillation:
    """Teacher logits of the fit taps, in the order of the fit rows, and the weight of the teacher in the loss."""

    logits: np.ndarray
    temperature: float = 4.0
    weight: float = 0.5


def _scaled(channels: int, width: float) -> int:
    return max(4, round(channels * width))


def _convolution(inputs: int, outputs: int, kernel: int, stride: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, (1, kernel), (1, stride), groups=groups),
        nn.BatchNorm2d(outputs, eps=0.001, momentum=0.01),
        nn.ReLU(),
    )


def _separable(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        _convolution(inputs, inputs, 5, groups=inputs),
        nn.AvgPool2d((1, 2)),
        _convolution(inputs, outputs, 1),
    )


class SignalEncoder(nn.Sequential):
    """Apply the convolution blocks to a signal in sweep input order."""

    def forward(self, signal: Tensor) -> Tensor:
        return super().forward(signal.permute(0, 3, 1, 2))


def audio_encoder(width: float, channels: tuple[int, int] | None = None) -> SignalEncoder:
    """Give `channels` to set the output channels of the first two convolutions instead of the width."""
    first, second = channels or (_scaled(16, width), _scaled(32, width))
    return SignalEncoder(
        _convolution(1, first, 9, stride=2),
        _convolution(first, second, 5, stride=2),
        _separable(second, second),
        _separable(second, AUDIO_EMBEDDING),
        nn.AvgPool2d((1, 46)),
        nn.Flatten(1),
    )


def imu_encoder(width: float) -> SignalEncoder:
    first = _scaled(16, width)
    return SignalEncoder(
        _convolution(6, first, 5),
        _convolution(first, IMU_EMBEDDING, 5, stride=2),
        nn.AvgPool2d((1, 46)),
        nn.Flatten(1),
    )


def _initialise(layer: nn.Module) -> None:
    if isinstance(layer, nn.Conv2d) and layer.groups > 1:
        # Glorot counts all input channels in the depthwise kernel and one multiplier.
        fan_sum = layer.weight.shape[-1] * (layer.in_channels + 1)
        bound = (6 / fan_sum) ** 0.5
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.Linear | nn.Conv2d):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


class TouchwoodCNN(nn.Module):
    """Use one encoder per sensor. Keep distinct auxiliary classifiers for each branch."""

    def __init__(
        self,
        boards: tuple[str, ...],
        sensors: str,
        n_classes: int,
        *,
        width: float = 1.0,
        n_time: int = 0,
        n_handcrafted: int = 0,
        branch_dropout: float = 0.15,
        audio_channels: tuple[int, int] | None = None,
    ):
        super().__init__()
        if not boards or len(set(boards)) != len(boards) or sensors not in ("microphone", "imu", "both"):
            raise ValueError("select distinct boards and a supported sensor choice")
        # The arguments that build the same architecture again.
        self.construction = {
            "boards": boards,
            "sensors": sensors,
            "n_classes": n_classes,
            "width": width,
            "n_time": n_time,
            "n_handcrafted": n_handcrafted,
        }
        if audio_channels is not None:
            self.construction["audio_channels"] = audio_channels
        self.boards = boards
        self.sensors = sensors
        self.width = width
        self.branch_dropout = branch_dropout
        self.extra_inputs = tuple(name for name, count in (("time", n_time), ("handcrafted", n_handcrafted)) if count)
        self.encoders = nn.ModuleDict()
        if sensors in ("microphone", "both"):
            self.encoders["audio"] = audio_encoder(width, audio_channels)
        if sensors in ("imu", "both"):
            self.encoders["imu"] = imu_encoder(width)
        dimensions = {"audio": AUDIO_EMBEDDING + 1, "imu": IMU_EMBEDDING}
        self.branches = tuple((sensor, board) for board in boards for sensor in self.encoders)
        self.auxiliary = nn.ModuleDict()
        if len(self.branches) > 1:
            for sensor, board in self.branches:
                self.auxiliary[f"{sensor}_{board}"] = nn.Linear(dimensions[sensor], n_classes)
        head_inputs = sum(dimensions[sensor] for sensor, _ in self.branches) + n_time + n_handcrafted
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(head_inputs, 32), nn.ReLU(), nn.Linear(32, n_classes))
        self.apply(_initialise)
        self.to(memory_format=torch.channels_last)

    def fuse(self, inputs: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Build the head input in board order. Include log-energy in each microphone branch."""
        features = {}
        for sensor, board in self.branches:
            name = f"{sensor}_{board}"
            branch = self.encoders[sensor](inputs[name])
            if sensor == "audio":
                branch = torch.cat((branch, inputs[f"loge_{board}"]), dim=1)
            if self.training and self.auxiliary and self.branch_dropout > 0:
                keep = torch.rand((len(branch), 1), device=branch.device) >= self.branch_dropout
                branch = branch * keep
            features[name] = branch
        fused = torch.cat((*features.values(), *(inputs[name] for name in self.extra_inputs)), dim=1)
        return fused, features

    def forward(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        fused, branches = self.fuse(inputs)
        return {
            "zone": self.head(fused),
            **{f"aux_{name}": layer(branches[name]) for name, layer in self.auxiliary.items()},
        }


def _zone_matrix(class_ids: np.ndarray, class_to_zone: ZoneMap, n_zones: int | None) -> Tensor:
    if not len(class_ids):
        raise ValueError("the zone map requires at least one fit class")
    if isinstance(class_to_zone, Mapping):
        if any(int(label) not in class_to_zone for label in class_ids):
            raise ValueError("the zone map needs an entry for each fit class")
        mapping = np.asarray([class_to_zone[int(label)] for label in class_ids])
        indices = np.asarray(list(class_to_zone.values()))
    else:
        mapping = np.asarray(class_to_zone)
        if mapping.ndim not in (1, 2):
            raise ValueError("use a zone index or probability row for each class")
        indices = mapping
        if len(mapping) != len(class_ids):
            if class_ids.min() < 0 or class_ids.max() >= len(mapping):
                raise ValueError("the zone map needs an entry for each fit class")
            mapping = mapping[class_ids]
    if mapping.ndim == 1:
        if not np.issubdtype(indices.dtype, np.integer) or (indices < 0).any():
            raise ValueError("zone indices must be integers in zone order")
        n_zones = int(indices.max()) + 1 if n_zones is None else n_zones
        if (indices >= n_zones).any():
            raise ValueError("zone indices must be integers in zone order")
        matrix = np.zeros((len(class_ids), n_zones), dtype=np.float32)
        matrix[np.arange(len(class_ids)), mapping] = 1
        mapping = matrix
    if (n_zones is not None and mapping.shape[1] != n_zones) or mapping.dtype.kind not in "biuf" or (mapping < 0).any():
        raise ValueError("the zone matrix has invalid values or dimensions")
    if not np.allclose(mapping.sum(axis=1), 1):
        raise ValueError("each class must assign a total probability of one to the zones")
    return torch.as_tensor(mapping, dtype=torch.float32)


def tensor_inputs(inputs: Inputs) -> dict[str, Tensor]:
    return {name: torch.as_tensor(values, dtype=torch.float32) for name, values in inputs.items()}


def _loss(
    outputs: dict[str, Tensor],
    targets: Tensor,
    loss_function: Callable[[Tensor, Tensor], Tensor],
    zone_loss: Tensor | None = None,
) -> Tensor:
    """Add the losses of the auxiliary classifiers to `zone_loss`, by default the same loss on the zone output."""
    if zone_loss is None:
        zone_loss = loss_function(outputs["zone"], targets)
    return zone_loss + AUXILIARY_LOSS_WEIGHT * sum(
        loss_function(logits, targets) for name, logits in outputs.items() if name != "zone"
    )


def distillation_loss(logits: Tensor, targets: Tensor, teacher_logits: Tensor, distillation: Distillation) -> Tensor:
    """Combine the loss on the labels with the divergence from the softened teacher probabilities."""
    temperature = distillation.temperature
    divergence = F.kl_div(
        (logits / temperature).log_softmax(dim=1),
        (teacher_logits / temperature).log_softmax(dim=1),
        reduction="batchmean",
        log_target=True,
    )
    # The square of the temperature keeps the size of the gradients when the temperature changes.
    return (1 - distillation.weight) * F.cross_entropy(logits, targets) + (
        distillation.weight * temperature**2 * divergence
    )


def _validation_loss(logits: Tensor, zones: Tensor, zone_matrix: Tensor) -> Tensor:
    log_probabilities = logits.log_softmax(dim=1)
    class_weights = zone_matrix.T[zones]
    log_zone_probabilities = torch.logsumexp(log_probabilities + class_weights.log(), dim=1)
    # Give a finite loss to a validation zone with no fit class.
    return -log_zone_probabilities.masked_fill(~class_weights.any(dim=1), log(1e-7)).mean()


def _validation_scheduler(optimizer: torch.optim.Optimizer, patience: int, mode: str = "min"):
    # The scheduler reduces the rate when the number of bad epochs exceeds its patience.
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=mode,
        factor=0.5,
        patience=max(patience // 2, 1) - 1,
        threshold=1e-4,
        threshold_mode="abs",
        eps=0,
    )


@dataclass
class TrainingResult:
    model: TouchwoodCNN
    class_to_zone: Tensor
    epochs: int
    best_epoch: int
    validation_accuracy: float

    @torch.inference_mode()
    def predict(self, inputs: Inputs, rows: np.ndarray) -> np.ndarray:
        """Return one probability column per zone, in zone order."""
        self.model.eval()
        tensors = tensor_inputs(inputs)
        batches = []
        for batch in range(0, len(rows), 128):
            selected = rows[batch : batch + 128]
            logits = self.model({name: values[selected] for name, values in tensors.items()})["zone"]
            batches.append(logits.softmax(dim=1) @ self.class_to_zone)
        return torch.cat(batches).numpy() if batches else np.empty((0, self.class_to_zone.shape[1]), dtype=np.float32)


def fit_cnn(
    inputs: Inputs,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    fit_targets: np.ndarray,
    validation_zones: np.ndarray,
    class_to_zone: ZoneMap,
    *,
    boards: tuple[str, ...],
    sensors: str,
    seed: int,
    learning_rate: float,
    width: float = 1.0,
    n_zones: int | None = None,
    augment: Augmentation | None = None,
    epochs: int = CNN_EPOCHS,
    patience: int = CNN_PATIENCE,
    threads: int = 1,
    reduce_on_zone_accuracy: bool = False,
    audio_channels: tuple[int, int] | None = None,
    initial: TouchwoodCNN | None = None,
    constrain: Callable[[TouchwoodCNN], None] | None = None,
    distillation: Distillation | None = None,
) -> TrainingResult:
    """Train on one CPU worker. Restore the first epoch with the best zone accuracy.

    Targets follow the order of the corresponding row arrays. A dictionary maps class identifiers
    to zone indices. An array with one row per fit class follows sorted class order. Longer arrays
    are indexed by class identifier. A matrix uses one column per zone. Use n_zones to retain empty
    trailing zones with an index map.

    The learning rate follows validation loss by default. For point targets, use
    `reduce_on_zone_accuracy` to follow validation zone accuracy instead.
    Calling `torch.set_num_threads` changes the thread count for the whole process.

    `initial` starts the training from a copy of a trained model, with its architecture. `constrain`
    changes the weights in place before the first step and after each step, so each epoch that the
    training can restore meets the constraint. `distillation` adds the teacher to the loss of the zone
    output. The auxiliary classifiers learn from the labels only.
    """
    fit_rows, validation_rows = np.asarray(fit_rows), np.asarray(validation_rows)
    fit_targets, validation_zones = np.asarray(fit_targets), np.asarray(validation_zones)
    if fit_targets.shape != fit_rows.shape or validation_zones.shape != validation_rows.shape:
        raise ValueError("supply one target per fit or validation row")
    if not len(fit_rows) or not len(validation_rows) or min(epochs, patience, threads) < 1:
        raise ValueError("fit and validation rows, epochs, patience and threads must be nonempty or positive")
    if np.intersect1d(fit_rows, validation_rows).size:
        raise ValueError("fit and validation rows must be disjoint")
    if not np.issubdtype(fit_targets.dtype, np.integer) or not np.issubdtype(validation_zones.dtype, np.integer):
        raise ValueError("fit targets and validation zones must be integers")
    class_ids, targets = np.unique(fit_targets, return_inverse=True)
    zone_matrix = _zone_matrix(class_ids, class_to_zone, n_zones)
    if (validation_zones < 0).any() or (validation_zones >= zone_matrix.shape[1]).any():
        raise ValueError("validation zones must be in zone order")

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    shuffle_seed, augmentation_seed = np.random.SeedSequence(seed).spawn(2)
    shuffle_rng = np.random.default_rng(shuffle_seed)
    augmentation_rng = np.random.default_rng(augmentation_seed)
    tensors = tensor_inputs(inputs)
    if initial is None:
        model = TouchwoodCNN(
            boards,
            sensors,
            len(class_ids),
            width=width,
            n_time=tensors["time"].shape[1] if "time" in tensors else 0,
            n_handcrafted=tensors["handcrafted"].shape[1] if "handcrafted" in tensors else 0,
            audio_channels=audio_channels,
        )
    else:
        if (initial.boards, initial.sensors, initial.head[-1].out_features) != (boards, sensors, len(class_ids)):
            raise ValueError("the initial model needs the same boards, sensors and classes")
        model = deepcopy(initial)
    if constrain is not None:
        constrain(model)
    teacher_logits = None
    if distillation is not None:
        teacher_logits = torch.as_tensor(distillation.logits, dtype=torch.float32)
        if teacher_logits.shape != (len(fit_rows), len(class_ids)):
            raise ValueError("supply one teacher logit for each fit row and class")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, eps=1e-7)
    scheduler = _validation_scheduler(optimizer, patience, mode="max" if reduce_on_zone_accuracy else "min")
    targets = torch.as_tensor(targets, dtype=torch.long)
    validation_targets = torch.as_tensor(validation_zones, dtype=torch.long)

    best_accuracy = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        order = shuffle_rng.permutation(len(fit_rows))
        for start in range(0, len(order), CNN_BATCH_SIZE):
            selected = order[start : start + CNN_BATCH_SIZE]
            rows = fit_rows[selected]
            batch = (
                {name: values[rows] for name, values in tensors.items()}
                if augment is None
                else tensor_inputs(augment(rows, augmentation_rng))
            )
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            zone_loss = None
            if teacher_logits is not None:
                zone_loss = distillation_loss(
                    outputs["zone"], targets[selected], teacher_logits[selected], distillation
                )
            _loss(outputs, targets[selected], F.cross_entropy, zone_loss).backward()
            optimizer.step()
            if constrain is not None:
                constrain(model)

        model.eval()
        validation_total = 0.0
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(validation_rows), CNN_BATCH_SIZE):
                rows = validation_rows[start : start + CNN_BATCH_SIZE]
                zones = validation_targets[start : start + len(rows)]
                outputs = model({name: values[rows] for name, values in tensors.items()})
                if not reduce_on_zone_accuracy:
                    loss = _loss(outputs, zones, lambda logits, zones: _validation_loss(logits, zones, zone_matrix))
                    validation_total += loss.item() * len(rows)
                scores = outputs["zone"].softmax(dim=1) @ zone_matrix
                correct += (scores.argmax(dim=1) == zones).sum().item()
        accuracy = correct / len(validation_rows)
        scheduler.step(accuracy if reduce_on_zone_accuracy else validation_total / len(validation_rows))
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_weights = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_weights)
    return TrainingResult(model, zone_matrix, epoch, best_epoch, best_accuracy)


def fine_tune_head(
    result: TrainingResult,
    inputs: Inputs,
    rows: np.ndarray,
    zones: np.ndarray,
    *,
    seed: int,
    epochs: int = HEAD_EPOCHS,
    learning_rate: float = HEAD_LEARNING_RATE,
) -> TrainingResult:
    """Return a copy of the fit with a head that trains on `rows`. The encoders do not change.

    The encoders and their batch normalisation stay frozen, so each row passes through them once. This
    is the calibration that a device can do: it stores the head inputs and updates the two layers of the
    head. No validation set stops the training, because a calibration has few taps. The fit does not change.
    """
    rows, zones = np.asarray(rows), torch.as_tensor(np.asarray(zones), dtype=torch.long)
    if not len(rows) or zones.shape != rows.shape or epochs < 1:
        raise ValueError("supply one zone for each calibration row, and at least one row and one epoch")
    # The class of each zone. The zone map of a fit with one class for each zone has one column per zone.
    targets = result.class_to_zone[:, zones].argmax(dim=0)
    if not (result.class_to_zone[targets, zones] == 1).all():
        raise ValueError("each calibration zone needs its own fit class")
    model = deepcopy(result.model)
    model.eval()
    with torch.no_grad():
        features, _ = model.fuse({name: values[rows] for name, values in tensor_inputs(inputs).items()})
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=learning_rate, eps=1e-7)
    model.head.train()
    for _ in range(epochs):
        order = generator.permutation(len(rows))
        for start in range(0, len(order), CNN_BATCH_SIZE):
            selected = order[start : start + CNN_BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model.head(features[selected]), targets[selected]).backward()
            optimizer.step()
    model.eval()
    return replace(result, model=model)


def cnn_fit_predict(
    inputs: Inputs,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    test_rows: np.ndarray,
    fit_targets: np.ndarray,
    validation_zones: np.ndarray,
    class_to_zone: ZoneMap,
    *,
    on_fit: Callable[[TrainingResult, Inputs, np.ndarray, np.ndarray], None] | None = None,
    **training_options,
) -> np.ndarray:
    """Fit the CNN and return the test taps' zone probabilities.

    If supplied, call `on_fit` with the restored fit, its inputs, and the fit and test rows.
    """
    result = fit_cnn(
        inputs, fit_rows, validation_rows, fit_targets, validation_zones, class_to_zone, **training_options
    )
    scores = result.predict(inputs, test_rows)
    if on_fit is not None:
        on_fit(result, inputs, fit_rows, test_rows)
    return scores
