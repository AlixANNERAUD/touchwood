"""Check the compression constraints, the channel removal and the experiment script on small arrays."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from sweep_data import make_dataset
from test_torch_cnn import window_inputs

from touchwood import compression
from touchwood.torch_cnn import Distillation, TouchwoodCNN, distillation_loss, fit_cnn, tensor_inputs

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)
    torch.manual_seed(7)


@pytest.fixture
def model():
    return TouchwoodCNN(("A", "B"), "both", 4, n_time=1).eval()


def train(inputs, **options):
    rows, zones = np.arange(24), np.tile(np.arange(4), 6)
    settings = {"boards": ("A",), "sensors": "both", "seed": 0, "learning_rate": 0.01, "epochs": 2, **options}
    return fit_cnn(inputs, rows[:16], rows[16:], zones[:16], zones[16:], np.arange(4), **settings)


def test_constraints_leave_out_depthwise_and_auxiliary_layers(model):
    names = set(compression.compressible_weights(model))
    assert names == {
        "encoders.audio.0.0",
        "encoders.audio.1.0",
        "encoders.audio.2.2.0",
        "encoders.audio.3.2.0",
        "encoders.imu.0.0",
        "encoders.imu.1.0",
        "head.1",
        "head.3",
    }


def test_parameter_count_of_the_firmware_models():
    assert compression.parameter_count(TouchwoodCNN(("B",), "both", 8)) == 8904
    assert compression.parameter_count(TouchwoodCNN(("A", "B"), "both", 8, n_time=1)) == 10504
    assert compression.parameter_count(TouchwoodCNN(("A", "B", "C"), "both", 8, n_time=2)) == 12104


def test_pruning_sets_the_smallest_weights_to_zero(model):
    before = model.head[1].weight.detach().clone()
    compression.MagnitudePruning(model, 0.75)(model)
    after = model.head[1].weight.detach()
    assert (after == 0).sum() == round(0.75 * after.numel())
    assert before[after == 0].abs().max() <= before[after != 0].abs().min()
    assert torch.equal(after[after != 0], before[after != 0])
    assert compression.zero_share(model) == pytest.approx(0.75, abs=0.01)
    with pytest.raises(ValueError, match="sparsity"):
        compression.MagnitudePruning(model, 1.0)


def test_clustering_finds_separate_groups_and_shares_their_mean(model):
    np.testing.assert_array_equal(compression.cluster(np.array([0.0, 5.0, 0.1, 5.2, 9.9, 10.0]), 3), [0, 1, 0, 1, 2, 2])
    constraint = compression.WeightClustering(model, 8)
    before = model.head[1].weight.detach().clone()
    constraint(model)
    after = model.head[1].weight.detach()
    assert len(after.unique()) <= 8
    group = constraint.assignments["head.1"].reshape(after.shape) == 3
    assert after[group].unique().item() == pytest.approx(before[group].mean().item(), abs=1e-6)


@pytest.mark.parametrize("technique", ["pruning", "clustering"])
def test_training_keeps_the_constraint_and_the_source(technique):
    inputs = window_inputs(("A",), "both", taps=24)
    source = train(inputs).model
    original = {name: value.clone() for name, value in source.state_dict().items()}
    if technique == "pruning":
        constraint = compression.MagnitudePruning(source, 0.6)
    else:
        constraint = compression.WeightClustering(source, 8)
    result = train(inputs, initial=source, constrain=constraint, learning_rate=0.001)
    for name, weight in compression.compressible_weights(result.model).items():
        assert not torch.equal(weight, original[f"{name}.weight"])
        if technique == "pruning":
            assert (weight[~constraint.masks[name]] == 0).all()
        else:
            assert len(weight.unique()) <= 8
    assert all(torch.equal(value, original[name]) for name, value in source.state_dict().items())
    with pytest.raises(ValueError, match="initial model"):
        train(inputs, initial=TouchwoodCNN(("B",), "both", 4))


def test_channel_removal_keeps_the_output_when_the_removed_channels_are_dead(model):
    encoder = model.encoders["audio"]
    dead = {0: [1, 4, 9, 15], 1: list(range(0, 16, 2)), 2: list(range(8))}
    with torch.no_grad():
        for block, channels in ((encoder[0], dead[0]), (encoder[1], dead[1]), (encoder[2][2], dead[2])):
            block[0].weight[channels] = 0
            block[0].bias[channels] = 0
            block[1].bias[channels] = 0
    # A dead channel gives a constant after a depthwise block. Its bias must not reach the next layer.
    for block in (encoder[2][0], encoder[3][0]):
        torch.nn.init.zeros_(block[0].bias)
        torch.nn.init.zeros_(block[1].bias)
    smaller = compression.remove_audio_channels(model, (12, 24)).eval()
    assert [encoder[0].out_channels for encoder in (smaller.encoders["audio"][0], smaller.encoders["audio"][1])] == [
        12,
        24,
    ]
    inputs = tensor_inputs(window_inputs(("A", "B"), "both", taps=3, time=True))
    with torch.inference_mode():
        torch.testing.assert_close(smaller(inputs)["zone"], model(inputs)["zone"], atol=1e-5, rtol=1e-4)
    # The saved construction builds the smaller architecture again.
    TouchwoodCNN(**smaller.construction).load_state_dict(smaller.state_dict())
    with pytest.raises(ValueError, match="smaller model"):
        compression.remove_audio_channels(model, (17, 24))


def test_fill_empty_channels_changes_only_the_empty_channels(model):
    from touchwood.torch_export import EMPTY_CHANNEL_WEIGHT, fill_empty_channels

    unchanged = fill_empty_channels(model).state_dict()
    assert all(torch.equal(value, unchanged[name]) for name, value in model.state_dict().items())
    convolution = model.encoders["audio"][1][0]
    with torch.no_grad():
        convolution.weight[[2, 5]] = 0
    filled = fill_empty_channels(model.eval())
    weight = filled.encoders["audio"][1][0].weight
    assert (weight[[2, 5]].flatten(1).abs().amax(dim=1) == EMPTY_CHANNEL_WEIGHT).all()
    assert (convolution.weight[[2, 5]] == 0).all()
    inputs = tensor_inputs(window_inputs(("A", "B"), "both", taps=3, time=True))
    with torch.inference_mode():
        torch.testing.assert_close(filled(inputs)["zone"], model(inputs)["zone"], atol=1e-3, rtol=1e-3)


def test_distillation_loss_is_the_label_loss_when_the_teacher_agrees_or_has_no_weight():
    logits, targets = torch.randn(5, 4), torch.tensor([0, 1, 2, 3, 0])
    labels = torch.nn.functional.cross_entropy(logits, targets)
    agreeing = Distillation(logits.numpy(), weight=0.5)
    assert distillation_loss(logits, targets, logits, agreeing) == pytest.approx(0.5 * labels.item(), abs=1e-6)
    teacher = torch.randn(5, 4)
    unused = Distillation(teacher.numpy(), weight=0.0)
    assert distillation_loss(logits, targets, teacher, unused) == pytest.approx(labels.item(), abs=1e-6)
    used = Distillation(teacher.numpy(), weight=1.0)
    assert distillation_loss(logits, targets, teacher, used) > 0


def test_the_teacher_changes_the_training():
    inputs = window_inputs(("A",), "both", taps=24)
    logits = np.random.default_rng(3).normal(size=(16, 4)).astype(np.float32)
    plain, distilled = train(inputs), train(inputs, distillation=Distillation(logits))
    assert not torch.equal(plain.model.head[1].weight, distilled.model.head[1].weight)
    with pytest.raises(ValueError, match="teacher logit"):
        train(inputs, distillation=Distillation(logits[:3]))


def test_tap_accuracies_use_the_pairs_and_the_band():
    scores = np.eye(3)[[0, 1, 2, 2, 0]] * 0.6 + 0.1
    result = compression.tap_accuracies(scores, [0, 0, 2, 2, 1], [[0, 1], [2, 3]], [False, False, True, True, True])
    assert result == {
        "single": pytest.approx(60),
        "double": 100.0,  # the first pair is a tie, and the first zone wins
        "band_single": pytest.approx(200 / 3),
        "band_double": 100.0,
    }
    assert np.isnan(compression.tap_accuracies(scores, [0] * 5, [], [False] * 5)["band_double"])


def test_zip_size_does_not_depend_on_the_order_and_zeros_compress():
    content = np.random.default_rng(0).integers(0, 256, 4000, dtype=np.uint8).tobytes()
    assert compression.zip_bytes({"a": content, "b": b"x"}) == compression.zip_bytes({"b": b"x", "a": content})
    assert compression.zip_bytes({"a": bytes(4000)}) < compression.zip_bytes({"a": content}) / 10


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    specification = importlib.util.spec_from_file_location("compression_script", SCRIPTS / "compression.py")
    module = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, "compression_script", module)
    specification.loader.exec_module(module)
    return module


def test_experiment_runs_every_variant_and_reports_the_paired_gain(script, tmp_path, monkeypatch):
    import train_single_board as training

    dataset = make_dataset(boards=tuple("ABCD"), taps_per_point=1, sessions=("s2",), conditions=("knuckle",))
    monkeypatch.setattr(training.S, "Dataset", lambda *arguments, **options: dataset)
    monkeypatch.setattr(training.S, "keep_tap_points", lambda raw, labels: (raw, labels))
    monkeypatch.setattr(
        training.recordings, "load_recordings", lambda data, session: ({"condition": ["knuckle"]}, dataset.labels)
    )
    assert len(script.variants()) == 18  # the number of fits in host/README.md
    # One small variant of each technique keeps the test short.
    for name, value in (("SPARSITIES", (0.5,)), ("CLUSTERS", (8,)), ("AUDIO_CHANNELS", ((8, 16),))):
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(script, "_EXPERIMENTS", script.load_experiments(tmp_path, "s2"))
    script.train_unit((tmp_path, 0, 0, 4, 1, script.variants()))

    saved = {path.parent.name: path for path in script.finished_fits(tmp_path)}
    assert set(saved) == set(script.variants())
    results = {name: json.loads((path / "result.json").read_text()) for name, path in saved.items()}
    assert results["pruned-0.5"]["zeros"] == pytest.approx(50, abs=0.5)
    assert results["channels-8-16"]["parameters"] == results["scratch-8-16"]["parameters"]
    assert results["channels-8-16"]["parameters"] < results["reference"]["parameters"]
    assert (results["teacher"]["boards"], results["distilled"]["boards"]) == ("ABCD", "B")
    assert len({json.dumps(result["taps"]) for result in results.values()}) == 1
    # The variants with the same boards share the file of the taps.
    assert (saved["reference"] / "test.npz").samefile(saved["pruned-0.5"] / "test.npz")
    assert script.train_unit((tmp_path, 0, 0, 4, 1, script.variants())).endswith("already done")

    summary = script.summarise(tmp_path)
    assert summary["distilled"]["control"] == "single"
    assert summary["channels-8-16"]["control"] == "retrained-8-16"
    assert summary["retrained-8-16"]["control"] == "scratch-8-16"
    assert summary["pruned-0.5"]["control"] == summary["clustered-8"]["control"] == "finetuned"
    assert summary["finetuned"]["control"] == "reference"
    expected = results["pruned-0.5"]["single"] - results["reference"]["single"]
    assert summary["pruned-0.5"]["float"]["single"] - summary["reference"]["float"]["single"] == pytest.approx(expected)
    assert "not exported" in script.report_text(summary)
