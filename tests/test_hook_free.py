"""The injector travels with get_control, and images are encoded before the first step."""

import pytest
import torch

STEPS = 2


@pytest.fixture
def controlled(jlc, vae, handles, text, hint):
    """Conditioning from the Orchestrator, optionally upgraded for inpainting."""
    orchestrator = jlc("nodes.jlc_flux2_controlnet_orchestrator_node").JLCFlux2ControlNetOrchestrator()
    adapter = jlc("nodes.jlc_flux2_controlnet_inpaint_adapter_node").JLCFlux2ControlNetInpaintAdapter()
    jlc("jlc_flux2_controlnet.hint_latent_cache").HINT_LATENT_CACHE.clear()
    jlc("jlc_flux2_controlnet.inpaint_context_cache").INPAINT_CONTEXT_CACHE.clear()

    def make(*seeds, inpaint=False, images=None):
        slots = {}
        for index, seed in enumerate(seeds, start=1):
            slots[f"control_image_{index}"] = hint(seed) if images is None else images
            slots[f"strength_{index}"] = 0.5
            slots[f"start_percent_{index}"] = 0.0
            slots[f"end_percent_{index}"] = 1.0
        conditioning = orchestrator.orchestrate(
            text(0), handles("a.safetensors"), vae, diagnostics=False, slot_count=len(seeds), **slots
        )[0]
        if inpaint:
            mask = torch.zeros(1, 64, 64)
            mask[:, 16:48, 16:48] = 1
            conditioning = adapter.apply_inpaint_context(conditioning, vae, hint(9), mask, False)[0]
        return conditioning

    return make


@pytest.fixture
def events(vae, monkeypatch):
    """The order of VAE encodes and denoising calls, which include get_control."""
    import comfy.samplers

    log = []
    encode = vae.encode
    monkeypatch.setattr(vae, "encode", lambda pixels: (log.append("encode"), encode(pixels))[1])
    calc = comfy.samplers.calc_cond_batch
    monkeypatch.setattr(comfy.samplers, "calc_cond_batch", lambda *a: (log.append("step"), calc(*a))[1])
    return log


@pytest.mark.parametrize("inpaint", [False, True])
def test_controls_do_not_switch_off_dynamic_vram(controlled, jlc, handles, text, hint, vae, inpaint):
    import comfy.sampler_helpers

    apply = jlc("nodes.jlc_flux2_controlnet_apply_node").JLCFlux2ControlNetApplyDiagnostic()
    single = apply.apply_controlnet(handles("b"), text(0), vae, hint(1), 0.5, 0.0, 1.0, False)[0]

    for conditioning in (single, controlled(1, 2, inpaint=inpaint)):
        assert not comfy.sampler_helpers.cond_has_hooks(conditioning)
        assert not comfy.sampler_helpers.cond_has_hooks([[None, {"control": conditioning[0][1]["control"].copy()}]])


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("inpaint, encodes", [(False, 2), (True, 3)])
def test_images_are_encoded_once_before_the_first_step(
    controlled, sample, events, jlc, monkeypatch, inpaint, encodes, cache
):
    if not cache:
        for module, name in (("hint_latent_cache", "HINT_LATENT_CACHE"), ("inpaint_context_cache", "INPAINT_CONTEXT_CACHE")):
            monkeypatch.setattr(getattr(jlc(f"jlc_flux2_controlnet.{module}"), name), "_enabled", False)
    # Positive and negative share the control, so ComfyUI starts it twice per run.
    conditioning = controlled(1, 2, inpaint=inpaint)
    first, _ = sample(conditioning)
    assert events == ["encode"] * encodes + ["step"] * STEPS

    events.clear()
    again, _ = sample(conditioning)
    assert events == ["encode"] * (0 if cache else encodes) + ["step"] * STEPS
    assert torch.equal(first, again)


def test_early_encoding_matches_encoding_in_the_step(controlled, sample, events, jlc, monkeypatch):
    conditioning = controlled(1, 2, inpaint=True)
    early, _ = sample(conditioning)

    jlc("jlc_flux2_controlnet.hint_latent_cache").HINT_LATENT_CACHE.clear()
    jlc("jlc_flux2_controlnet.inpaint_context_cache").INPAINT_CONTEXT_CACHE.clear()
    for module, name in (("control", "JLCFlux2Control"), ("inpaint_control", "JLCFlux2InpaintControl")):
        monkeypatch.setattr(
            getattr(jlc(f"jlc_flux2_controlnet.{module}"), name), "_prepare_before_first_step", lambda *_: None
        )
    events.clear()
    late, _ = sample(conditioning)
    assert events == ["step"] + ["encode"] * 3 + ["step"] * (STEPS - 1)
    assert torch.equal(early, late)


def test_an_area_conditioning_is_encoded_for_its_own_size(controlled, sample, side_model):
    conditioning = controlled(1)
    whole, _ = sample(conditioning)
    area = [[c, {**options, "area": (2, 4, 0, 0)}] for c, options in conditioning]

    latent, evaluations = sample(area)
    assert evaluations == STEPS
    assert torch.isfinite(latent).all() and not torch.equal(latent, whole)


def test_an_interrupted_run_leaves_nothing_behind(controlled, sample, events, base_model, monkeypatch, hint):
    conditioning = controlled(1)
    expected, _ = sample(conditioning)
    control = conditioning[0][1]["control"].children[0]

    def interrupted(*_, **__):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(base_model.model, "apply_model", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            sample(conditioning)
    if control.cond_hint is not None:
        control.cond_hint.zero_()
    assert torch.equal(sample(conditioning)[0], expected)


@pytest.mark.parametrize("dynamic, left_free", [(True, 0), (False, 900)])
def test_restoring_models_leaves_room_for_sampling(jlc, vae, monkeypatch, dynamic, left_free):
    import types
    import comfy.model_management as management

    model = types.SimpleNamespace(load_device="gpu", is_dynamic=lambda: dynamic)
    restored = []
    monkeypatch.setattr(management, "loaded_models", lambda **_: [model])
    monkeypatch.setattr(management, "get_free_memory", lambda device: 1000)
    monkeypatch.setattr(management, "extra_reserved_memory", lambda: 100)
    monkeypatch.setattr(management, "load_models_gpu", lambda models, memory_required: restored.append((models, memory_required)))

    jlc("jlc_flux2_controlnet.hint_preparation").encode_with_vae(vae, torch.zeros(1, 64, 64, 3))
    assert restored == [([model], left_free)]


def test_the_wrapper_is_added_to_this_forward_only(jlc):
    import comfy.patcher_extension as pe

    hooks = jlc("jlc_flux2_controlnet.hooks")
    other = object()
    shared = {pe.WrappersMP.DIFFUSION_MODEL: {"other": [other]}}
    options = {"wrappers": shared}

    requests = hooks.open_injection_requests(options)
    assert hooks.open_injection_requests(options) is requests
    assert pe.get_all_wrappers(pe.WrappersMP.DIFFUSION_MODEL, options) == [other, hooks.flux2_injection_wrapper]
    assert shared == {pe.WrappersMP.DIFFUSION_MODEL: {"other": [other]}}
