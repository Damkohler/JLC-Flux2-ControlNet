"""Injection ownership and deferred checkpoint reads against ComfyUI's real sampler."""

import types

import pytest
import torch

STEPS = 2


@pytest.fixture
def apply(jlc, vae):
    node = jlc("nodes.jlc_flux2_controlnet_apply_node").JLCFlux2ControlNetApplyDiagnostic()

    def run(control, conditioning, image, strength):
        return node.apply_controlnet(control, conditioning, vae, image, strength, 0.0, 1.0, False)[0]

    return run


@pytest.fixture
def orchestrate(jlc, vae):
    node = jlc("nodes.jlc_flux2_controlnet_orchestrator_node").JLCFlux2ControlNetOrchestrator()

    def run(control, conditioning, images, strengths):
        slots = {}
        for index, (image, strength) in enumerate(zip(images, strengths), start=1):
            slots[f"control_image_{index}"] = image
            slots[f"strength_{index}"] = strength
            slots[f"start_percent_{index}"] = 0.0
            slots[f"end_percent_{index}"] = 1.0
        return node.orchestrate(
            conditioning, control, vae, diagnostics=False, slot_count=len(images), **slots
        )[0]

    return run


def test_two_loaders_in_one_chain_match_the_flat_composition(
    handles, apply, orchestrate, sample, text, hint
):
    first, second = handles("bf16.safetensors"), handles("fp8.safetensors")
    chained = apply(second, apply(first, text(0), hint(1), 0.75), hint(2), 0.5)
    flat = orchestrate(first, text(0), (hint(1), hint(2)), (0.75, 0.5))

    chained_latent, chained_evaluations = sample(chained)
    flat_latent, flat_evaluations = sample(flat)

    assert chained_evaluations == flat_evaluations == 2 * STEPS
    assert torch.equal(chained_latent, flat_latent)
    assert not torch.equal(flat_latent, sample(text(0))[0])


def test_separately_controlled_positive_and_negative_inject_once(
    handles, apply, orchestrate, sample, text, hint
):
    loader = handles("bf16.safetensors")
    composed = [orchestrate(loader, text(i), (hint(1),), (0.75,)) for i in range(2)]
    shared = [apply(loader, text(i), hint(1), 0.75) for i in range(2)]

    composed_latent, evaluations = sample(*composed, cfg=3.0)
    shared_latent, _ = sample(*shared, cfg=3.0)

    assert evaluations == 2 * STEPS
    assert torch.allclose(composed_latent, shared_latent, atol=1e-5)


def test_combined_orchestrated_conditionings_inject_once(handles, orchestrate, sample, text, hint):
    loader = handles("bf16.safetensors")
    combined = orchestrate(loader, text(0) + text(1), (hint(1),), (0.75,))

    assert sample(combined)[1] == 2 * STEPS


def _track(output):
    """What ComfyUI's executor does with a node output that another node consumes."""
    import comfy.model_patcher

    tracker = comfy.model_patcher.PromptModelTracker()
    tracker.add(output)
    tracker.end()


def test_checkpoint_is_read_for_an_active_control_only(handles, apply, orchestrate, text, hint):
    loader = handles("bf16.safetensors")

    _track(loader)
    _track(apply(loader, text(0), hint(1), 0.0))
    _track(orchestrate(loader, text(0), (hint(1), hint(2)), (0.0, 0.0)))
    assert handles.reads == []

    _track(apply(loader, text(0), hint(1), 0.75))
    _track(orchestrate(loader, text(0), (hint(1),), (0.75,)))
    assert handles.reads == ["bf16.safetensors"]


def test_loader_forwards_the_storage_policy(jlc, tmp_path, monkeypatch):
    import comfy.model_patcher
    import comfy.ops
    from safetensors.torch import save_file

    loader = jlc("jlc_flux2_controlnet.loader")
    model = jlc("jlc_flux2_controlnet.model").JLCFlux2ControlModel(
        hidden_size=48, control_in_dim=260, num_blocks=4, num_attention_heads=2,
        attention_head_dim=24, operations=comfy.ops.disable_weight_init,
        dtype=torch.float32, device="cpu",
    )
    path = tmp_path / "control.safetensors"
    save_file({k: torch.zeros_like(v) for k, v in model.state_dict().items()}, str(path))

    seen = {}
    monkeypatch.setattr(loader.comfy, "storage", types.SimpleNamespace(
        annotate_state_dict=lambda *a: None,
        state_dict_fast_disk=lambda sd: seen.setdefault("keys", len(sd)) > 0,
    ))
    monkeypatch.setattr(loader.comfy.model_management, "unet_dtype", lambda **k: torch.float32)

    handle = loader.LazyFlux2ControlHandle(str(path)).materialize()
    assert seen["keys"] == len(model.state_dict())
    assert handle.control_model_wrapped.fast_disk is True
