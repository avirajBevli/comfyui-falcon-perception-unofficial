"""Checks that ComfyUI can load and evict the model.

These tests need ComfyUI on the path and a CUDA GPU, and are skipped without them:

    PYTHONPATH=/path/to/ComfyUI pytest tests

They use a tiny stand-in model, so no weights are downloaded.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

if importlib.util.find_spec("comfy") is None or importlib.util.find_spec("folder_paths") is None:
    pytest.skip("ComfyUI is not on the path", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

import comfy.model_management as mm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def nodes():
    """The node package, imported the way ComfyUI does it (the folder name is not a valid module name)."""
    spec = importlib.util.spec_from_file_location(
        "falcon_perception_nodes", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return sys.modules[spec.name + ".nodes"]


class FakeHFModel(torch.nn.Module):
    """Like a transformers model: `device` is a read-only property."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(256, 256)
        self.b = torch.nn.Linear(256, 256)
        self.register_buffer("table", torch.ones(4), persistent=False)
        self.fail = False

    @property
    def device(self):
        return self.a.weight.device

    def generate(self, images, queries, **kwargs):
        if self.fail:
            raise RuntimeError("generate failed")
        assert devices(self) == {"cuda"}
        self.b(self.a(torch.zeros(1, 256, device=self.device)))
        return [[] for _ in images]


def devices(model) -> set[str]:
    return {t.device.type for t in [*model.parameters(), *model.buffers()]}


@pytest.fixture
def handle(nodes):
    mm.unload_all_models()
    patcher = nodes.FalconPerceptionPatcher(
        nodes.FalconPerception(FakeHFModel()), load_device=mm.get_torch_device(), offload_device=CPU,
    )
    yield nodes.FalconPerceptionHandle(patcher, "repo", "main", torch.float32, False)
    mm.unload_all_models()


def segment(nodes, handle, keep_model_loaded=True):
    return nodes.FalconPerceptionSegment().segment(
        handle, torch.zeros(1, 64, 64, 3), "cat", 0, "model order", 0.5, 256, 3.0, keep_model_loaded,
    )


def test_kept_model_is_evicted_when_comfyui_needs_vram(nodes, handle):
    segment(nodes, handle)
    assert devices(handle.model) == {"cuda"}
    assert handle.patcher in mm.loaded_models()

    # One byte short: a partial unload would be enough, but this model must move as a whole.
    mm.free_memory(mm.get_free_memory(mm.get_torch_device()) + 1, mm.get_torch_device())
    assert devices(handle.model) == {"cpu"}
    assert handle.patcher not in mm.loaded_models()

    segment(nodes, handle)
    assert devices(handle.model) == {"cuda"}


def test_keep_model_loaded_off_unloads_only_this_model(nodes, handle):
    other = nodes.FalconPerceptionPatcher(
        nodes.FalconPerception(FakeHFModel()), load_device=mm.get_torch_device(), offload_device=CPU,
    )
    mm.load_models_gpu([other])
    segment(nodes, handle, keep_model_loaded=False)
    assert devices(handle.model) == {"cpu"}
    assert mm.loaded_models() == [other]


def test_model_is_unloaded_when_generate_fails(nodes, handle):
    handle.model.fail = True
    with pytest.raises(RuntimeError, match="generate failed"):
        segment(nodes, handle, keep_model_loaded=False)
    assert devices(handle.model) == {"cpu"}


@pytest.mark.parametrize("state", ["LOW_VRAM", "NO_VRAM"])
def test_low_vram_modes_still_load_the_whole_model(nodes, handle, monkeypatch, state):
    monkeypatch.setattr(mm, "vram_state", mm.VRAMState[state])
    segment(nodes, handle)
    assert devices(handle.model) == {"cuda"}
