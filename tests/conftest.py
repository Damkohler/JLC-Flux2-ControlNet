"""Shared fixtures: small random FLUX.2 models run through ComfyUI's real sampler on CPU.

Point COMFYUI_PATH at a ComfyUI checkout, then run ``pytest tests`` from the repository root.
"""

import importlib
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COMFYUI = os.environ.get("COMFYUI_PATH")

if COMFYUI:
    sys.path.insert(0, COMFYUI)
    from comfy.cli_args import args

    args.cpu = True

    # The package directory name is not importable, so expose it under an alias
    # without running the ComfyUI registration in __init__.py.
    package = types.ModuleType("jlc_flux2")
    package.__path__ = [str(ROOT)]
    sys.modules.setdefault("jlc_flux2", package)


def pytest_ignore_collect(collection_path, config):
    return True if not COMFYUI and collection_path.name.startswith("test_") else None


HIDDEN, HEADS = 48, 2


def _randomize(module, seed):
    import torch

    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.1)
    return module.eval()


@pytest.fixture(autouse=True)
def fresh_model_registry():
    """Forget the previous test's models, which ComfyUI still lists after they are freed."""
    yield
    import comfy.model_management

    comfy.model_management.current_loaded_models.clear()


@pytest.fixture
def jlc():
    def load(name):
        return importlib.import_module(f"jlc_flux2.{name}")

    return load


@pytest.fixture
def base_model():
    """A native ModelPatcher around a tiny random FLUX.2 diffusion model."""
    import torch
    import comfy.model_patcher
    import comfy.supported_models

    config = comfy.supported_models.Flux2(dict(
        image_model="flux2", in_channels=128, out_channels=128, vec_in_dim=None,
        context_in_dim=16, hidden_size=HIDDEN, mlp_ratio=3.0, num_heads=HEADS, depth=8,
        depth_single_blocks=1, axes_dim=[6, 6, 6, 6], theta=2000, patch_size=1,
        qkv_bias=False, guidance_embed=True, txt_ids_dims=[3], global_modulation=True,
        mlp_silu_act=True, ops_bias=False,
    ))
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({}, device="cpu")
    _randomize(model.diffusion_model, 1)
    device = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=device, offload_device=device)


@pytest.fixture
def side_model(jlc):
    """A tiny random side model that counts its evaluations."""
    import torch
    import comfy.ops

    model = _randomize(jlc("jlc_flux2_controlnet.model").JLCFlux2ControlModel(
        hidden_size=HIDDEN, control_in_dim=260, num_blocks=4, num_attention_heads=HEADS,
        attention_head_dim=HIDDEN // HEADS, operations=comfy.ops.disable_weight_init,
        dtype=torch.float32, device="cpu",
    ), 11)
    model.evaluations = 0
    forward = model.forward_control

    def counted(**kwargs):
        model.evaluations += 1
        return forward(**kwargs)

    model.forward_control = counted
    return model


class FakeVAE:
    """Deterministic stand-in: 16x spatial compression to 128 channels."""

    def __init__(self):
        self.first_stage_model = self

    def spacial_compression_encode(self):
        return 16

    def encode(self, pixels):
        import torch

        small = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1).float(), 16)
        return small.repeat(1, 43, 1, 1)[:, :128]


@pytest.fixture
def vae():
    return FakeVAE()


@pytest.fixture
def handles(jlc, side_model, tmp_path, monkeypatch):
    """Create Loader outputs whose lazy handles materialize the shared tiny model."""
    import torch
    import comfy.model_patcher

    loader = jlc("jlc_flux2_controlnet.loader")
    reads = []

    def materialize(self):
        if self.control_model_wrapped is None:
            reads.append(self.checkpoint_name)
            device = torch.device("cpu")
            self.control_model = side_model
            self.load_device = device
            self.control_model_wrapped = comfy.model_patcher.ModelPatcher(
                side_model, load_device=device, offload_device=device
            )
        return self

    monkeypatch.setattr(loader.LazyFlux2ControlHandle, "materialize", materialize)

    def make(name):
        path = tmp_path / name
        path.touch()
        return loader.load_jlc_flux2_controlnet(str(path), checkpoint_name=name)

    make.reads = reads
    return make


@pytest.fixture
def sample(base_model, side_model):
    """Two Euler steps through ComfyUI's CFGGuider; returns (latent, side evaluations)."""
    import torch
    import comfy.sample
    import comfy.samplers

    def run(positive, negative=None, cfg=1.0):
        side_model.evaluations = 0
        torch.manual_seed(3)
        noise = torch.randn(1, 128, 4, 4)
        guider = comfy.samplers.CFGGuider(base_model)
        guider.set_conds(positive, negative if negative is not None else positive)
        guider.set_cfg(cfg)
        latent = guider.sample(
            noise, torch.zeros_like(noise), comfy.samplers.sampler_object("euler"),
            torch.tensor([1.0, 0.5, 0.0]), disable_pbar=True, seed=0,
        )
        return latent, side_model.evaluations

    return run


@pytest.fixture
def text():
    import torch

    def make(seed):
        return [[torch.randn(1, 5, 16, generator=torch.Generator().manual_seed(seed)), {}]]

    return make


@pytest.fixture
def hint():
    import torch

    def make(seed):
        return torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(seed))

    return make
