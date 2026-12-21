"""``--backbone module:attr`` — a custom backbone from the command line (#188)."""

import textwrap

import pytest
import torch

from tests.cli.conftest import FAKE_BACKBONE
from visbench.backbones.custom import CustomBackbone
from visbench.cli.backbone_spec import (
    construct_backbone,
    is_custom_spec,
    load_custom_backbone,
    resolve_backbone,
)
from visbench.results import read_records

#: A tiny conv model wrapped as a CustomBackbone. Deterministic weights, so two
#: constructions hash alike and share one cache entry.
MODEL_FILE = textwrap.dedent(
    """
    import numpy as np
    import torch
    import torch.nn as nn
    from visbench.backbones.custom import CustomBackbone

    def _preprocess(image):
        array = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255
        return torch.from_numpy(array).permute(2, 0, 1)

    def _model():
        torch.manual_seed(1234)
        return nn.Conv2d(3, 8, kernel_size=16, stride=16)

    def make(device=None):
        return CustomBackbone(
            _model(), preprocess=_preprocess, name="tiny_conv", image_size=64, device=device
        )

    def make_without_device():
        return CustomBackbone(_model(), preprocess=_preprocess, name="tiny_conv", image_size=64)

    instance = make("cpu")
    unnamed = CustomBackbone(_model(), preprocess=_preprocess, image_size=64)
    impostor = CustomBackbone(_model(), preprocess=_preprocess, name="dinov2_vits14")

    def bare_module():
        return _model()

    not_a_backbone = 42
    """
)


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "my_models.py"
    path.write_text(MODEL_FILE)
    return path


class TestSpec:
    def test_a_registry_name_is_not_a_spec(self):
        assert not is_custom_spec("dinov2_vits14")
        assert not is_custom_spec(None)
        assert is_custom_spec("pkg.models:make")

    def test_a_registry_name_passes_through_unconstructed(self):
        # run() must still build it after set_seed, as it always has.
        assert resolve_backbone("dinov2_vits14") == "dinov2_vits14"

    def test_a_factory_from_a_file(self, model_file):
        backbone = load_custom_backbone(f"{model_file}:make", device="cpu")
        assert isinstance(backbone, CustomBackbone)
        assert backbone.name == "tiny_conv"

    def test_a_factory_without_a_device_parameter(self, model_file):
        assert load_custom_backbone(f"{model_file}:make_without_device").name == "tiny_conv"

    def test_an_instance(self, model_file):
        assert load_custom_backbone(f"{model_file}:instance").name == "tiny_conv"

    def test_a_dotted_module(self, model_file, monkeypatch):
        monkeypatch.syspath_prepend(str(model_file.parent))
        assert load_custom_backbone("my_models:make").name == "tiny_conv"

    def test_construct_returns_an_object_for_either_form(self, model_file):
        assert construct_backbone(f"{model_file}:make", device="cpu").name == "tiny_conv"
        assert construct_backbone(FAKE_BACKBONE, device="cpu").name == "fake_vit"


class TestRefusals:
    def test_the_default_name_is_refused(self, model_file):
        with pytest.raises(ValueError, match="CustomBackbone's default"):
            load_custom_backbone(f"{model_file}:unnamed")

    def test_a_registered_name_is_refused(self, model_file):
        # It would replace that column on a board (latest_per_backbone keys on it).
        with pytest.raises(ValueError, match="registered backbone"):
            load_custom_backbone(f"{model_file}:impostor")

    def test_a_bare_module_is_refused_with_a_pointer(self, model_file):
        with pytest.raises(TypeError, match="CustomBackbone"):
            load_custom_backbone(f"{model_file}:bare_module")

    def test_a_non_callable_is_refused(self, model_file):
        with pytest.raises(TypeError, match="not a backbone or a factory"):
            load_custom_backbone(f"{model_file}:not_a_backbone")

    @pytest.mark.parametrize(
        ("suffix", "message"),
        [(":missing", "has no attribute"), ("", "")],
    )
    def test_a_bad_attribute(self, model_file, suffix, message):
        if not suffix:
            with pytest.raises(ValueError, match="not 'module:attr'"):
                load_custom_backbone(f"{model_file}:")
            return
        with pytest.raises(ValueError, match=message):
            load_custom_backbone(f"{model_file}{suffix}")

    def test_a_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="no file"):
            load_custom_backbone(f"{tmp_path / 'absent.py'}:make")

    def test_a_missing_module(self):
        with pytest.raises(ValueError, match="cannot import module"):
            load_custom_backbone("no_such_package_here:make")


class TestRunCommand:
    def _run(self, run_cli, spec, data, cache_dir, results, *extra):
        return run_cli(
            "run", "classification", "--data", str(data), "--backbone", spec,
            "--device", "cpu", "--cache", str(cache_dir), "--results", str(results),
            "--epochs", "5", *extra,
        )  # fmt: skip

    def test_a_custom_backbone_runs_end_to_end(
        self, run_cli, image_folder, model_file, cache_dir, tmp_path
    ):
        results = tmp_path / "out.jsonl"
        result = self._run(run_cli, f"{model_file}:make", image_folder, cache_dir, results)
        assert result.code == 0, result.err
        (record,) = read_records(results)
        assert record.backbone == "tiny_conv"
        assert record.task == "classification"

    def test_it_reproduces_the_python_escape_hatch(
        self, run_cli, image_folder, model_file, cache_dir, tmp_path
    ):
        """The CLI constructs before run()'s set_seed, as examples/custom_backbone.py
        does, so the same model scores identically from the CLI and from Python."""
        import visbench
        from visbench.cache import FeatureCache
        from visbench.data import ImageFolderDataset

        results, saved = tmp_path / "cli.jsonl", tmp_path / "head.pt"
        assert (
            self._run(
                run_cli, f"{model_file}:make", image_folder, cache_dir, results,
                "--save-probe", str(saved),
            ).code
            == 0
        )  # fmt: skip
        cli_head = torch.load(saved, weights_only=True)["head_state"]

        backbone = load_custom_backbone(f"{model_file}:make", device="cpu")
        # device= as the CLI's --device sets it, or a GPU node fits the head on CUDA.
        probe = visbench.get_probe("classification", epochs=5, device="cpu")
        python = visbench.run(
            backbone,
            probe,
            ImageFolderDataset(image_folder / "val"),
            train_dataset=ImageFolderDataset(image_folder / "train"),
            cache=FeatureCache(root=cache_dir),
            results=None,
        )
        # Weights, not metrics: these fixture classes are colour-separable, so
        # top-1 reads 1.0 however the RNG is threaded. The seed decides the
        # head's initialisation, and that is what has to match.
        python_head = python.probe.head.state_dict()
        assert cli_head.keys() == python_head.keys()
        for key, value in python_head.items():
            assert torch.equal(cli_head[key], value), key

    def test_a_refused_spec_is_one_line_not_a_traceback(
        self, run_cli, image_folder, model_file, cache_dir, tmp_path
    ):
        result = self._run(
            run_cli, f"{model_file}:impostor", image_folder, cache_dir, tmp_path / "o.jsonl"
        )
        assert result.code != 0
        assert "registered backbone" in result.err
        assert "Traceback" not in result.err


def test_cache_clear_resolves_a_custom_backbone(run_cli, model_file, cache_dir):
    result = run_cli(
        "cache", "clear", "--cache", str(cache_dir), "--backbone", f"{model_file}:make", "--yes"
    )
    assert result.code == 0
    assert "removed 0 entries" in result.out


def test_the_conv_model_is_deterministic(model_file):
    a = load_custom_backbone(f"{model_file}:make", device="cpu")
    b = load_custom_backbone(f"{model_file}:make", device="cpu")
    assert a.cache_key() == b.cache_key()
    assert torch.equal(next(a.model.parameters()), next(b.model.parameters()))
