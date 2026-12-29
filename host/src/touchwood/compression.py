"""Compress a trained tap CNN: magnitude pruning, weight clustering and removal of audio channels.

`MagnitudePruning` and `WeightClustering` are constraints for `touchwood.torch_cnn.fit_cnn`
(`constrain`): the training applies them after each step. They act on the weights of the pointwise and
standard convolutions of the encoders and on the dense layers of the head. They leave out the biases, the
batch normalisation and the depthwise convolutions, which hold few weights. They also leave out the
auxiliary classifiers, which the export drops.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor, nn

from .torch_cnn import TouchwoodCNN

CLUSTERING_ITERATIONS = 100


def compressible_weights(model: TouchwoodCNN) -> dict[str, nn.Parameter]:
    """The weights that the constraints change, by layer name."""
    weights = {}
    for name, layer in model.named_modules():
        if name.startswith("auxiliary"):
            continue
        if isinstance(layer, nn.Linear) or (isinstance(layer, nn.Conv2d) and layer.groups == 1):
            weights[name] = layer.weight
    return weights


class MagnitudePruning:
    """Keep the smallest weights of each layer at zero. The trained model chooses the weights once."""

    def __init__(self, model: TouchwoodCNN, sparsity: float):
        if not 0 <= sparsity < 1:
            raise ValueError("the sparsity must be at least 0 and less than 1")
        self.masks = {}
        for name, weight in compressible_weights(model).items():
            count = round(sparsity * weight.numel())
            mask = torch.ones(weight.numel(), dtype=torch.bool)
            mask[weight.detach().abs().flatten().argsort(stable=True)[:count]] = False
            self.masks[name] = mask.reshape(weight.shape)

    @torch.no_grad()
    def __call__(self, model: TouchwoodCNN) -> None:
        for name, weight in compressible_weights(model).items():
            weight.mul_(self.masks[name])


def cluster(values: np.ndarray, clusters: int) -> np.ndarray:
    """The cluster of each value: k-means in one dimension from centroids at equal intervals."""
    centroids = np.linspace(values.min(), values.max(), clusters)
    assignment = np.full(len(values), -1)
    for _ in range(CLUSTERING_ITERATIONS):
        nearest = np.abs(values[:, None] - centroids).argmin(axis=1)
        if (nearest == assignment).all():
            break
        assignment = nearest
        count = np.bincount(assignment, minlength=clusters)
        total = np.bincount(assignment, weights=values, minlength=clusters)
        # A cluster without a value keeps its centroid.
        centroids = np.where(count > 0, total / np.maximum(count, 1), centroids)
    return assignment


class WeightClustering:
    """Give one value to all the weights of a cluster. Each layer has its own clusters.

    The clusters do not change after the start. The mean of a cluster after a training step is its new
    value, so the training moves the shared values.
    """

    def __init__(self, model: TouchwoodCNN, clusters: int):
        if clusters < 2:
            raise ValueError("use at least two clusters")
        self.clusters = clusters
        self.assignments = {
            name: torch.as_tensor(cluster(weight.detach().double().numpy().ravel(), clusters))
            for name, weight in compressible_weights(model).items()
        }

    @torch.no_grad()
    def __call__(self, model: TouchwoodCNN) -> None:
        for name, weight in compressible_weights(model).items():
            assignment = self.assignments[name]
            total = torch.zeros(self.clusters, dtype=torch.float64).index_add_(0, assignment, weight.flatten().double())
            count = torch.bincount(assignment, minlength=self.clusters).clamp(min=1)
            weight.copy_((total / count)[assignment].reshape(weight.shape))


def _strongest(block: nn.Sequential, count: int) -> Tensor:
    """The output channels of a convolution block with the largest weights after the batch normalisation."""
    convolution, normalisation, _ = block
    if not 0 < count <= convolution.out_channels:
        raise ValueError("the smaller model needs between one channel and the channels of the source")
    scale = normalisation.weight.abs() / (normalisation.running_var + normalisation.eps).sqrt()
    strength = convolution.weight.detach().abs().sum(dim=(1, 2, 3)) * scale.detach()
    return strength.argsort(descending=True, stable=True)[:count].sort().values


def remove_audio_channels(model: TouchwoodCNN, channels: tuple[int, int]) -> TouchwoodCNN:
    """Return a smaller model with the strongest channels of the audio encoder.

    `channels` are the outputs of the first and of the second convolution. The first separable block keeps
    as many outputs as the second convolution, as in the architecture. The 32 outputs of the encoder
    and all the other layers do not change. Train the result again: it is less accurate than its source.
    """
    encoder = model.encoders["audio"]
    first = _strongest(encoder[0], channels[0])
    second = _strongest(encoder[1], channels[1])
    third = _strongest(encoder[2][2], channels[1])
    # Each block with the outputs and the inputs that it keeps. None keeps all of them. A depthwise
    # convolution has one input for each output, so its weights have no input to select.
    kept = {
        "0": (first, None),
        "1": (second, first),
        "2.0": (second, None),
        "2.2": (third, second),
        "3.0": (third, None),
        "3.2": (None, third),
    }
    weights = dict(model.state_dict())
    for block, (outputs, inputs) in kept.items():
        prefix = f"encoders.audio.{block}."
        for name in [name for name in weights if name.startswith(prefix) and weights[name].ndim]:
            if inputs is not None and weights[name].ndim == 4:
                weights[name] = weights[name][:, inputs]
            if outputs is not None:
                weights[name] = weights[name][outputs]
    smaller = TouchwoodCNN(**{**model.construction, "audio_channels": tuple(channels)})
    smaller.load_state_dict(weights)
    return smaller


def zip_bytes(parts: Mapping[str, bytes]) -> int:
    """The size of a zip archive of the `.tflite` parts, with the strongest DEFLATE compression."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(parts):
            # A fixed date gives the same archive for the same parts.
            archive.writestr(zipfile.ZipInfo(f"{name}.tflite"), parts[name], zipfile.ZIP_DEFLATED, 9)
    return len(buffer.getvalue())


def parameter_count(model: TouchwoodCNN) -> int:
    """The weights and biases of the exported model.

    The export folds the batch normalisation into the convolutions and drops the auxiliary classifiers.
    """
    return sum(
        parameter.numel()
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Conv2d | nn.Linear) and not name.startswith("auxiliary")
        for parameter in layer.parameters()
    )


def zero_share(model: TouchwoodCNN) -> float:
    """The share of zeros in the weights that the constraints change."""
    weights = compressible_weights(model).values()
    return sum(int((weight == 0).sum()) for weight in weights) / sum(weight.numel() for weight in weights)


def tap_accuracies(scores: np.ndarray, zones: np.ndarray, pairs: np.ndarray, outside: np.ndarray) -> dict[str, float]:
    """The accuracies of the scored taps in percent: single and double taps, for all taps and outside the band.

    `pairs` holds the positions of the two taps of each double tap in `scores`. `outside` is true for the
    taps outside the dead band. The two taps of a pair are on one point, so they are on the same side.
    """
    zones, outside = np.asarray(zones), np.asarray(outside, dtype=bool)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    single = scores.argmax(axis=1) == zones
    double = scores[pairs].mean(axis=1).argmax(axis=1) == zones[pairs[:, 0]]
    groups = {
        "single": single,
        "double": double,
        "band_single": single[outside],
        "band_double": double[outside[pairs[:, 0]]],
    }
    return {name: 100 * float(correct.mean()) if len(correct) else float("nan") for name, correct in groups.items()}
