"""Residual ownership: exact arithmetic, and each tensor released as early as possible."""

import weakref

import pytest
import torch

STRENGTHS = [(1.0,), (0.6,), (1.0, 0.5), (0.75, 0.5), (0.5, -0.25), (0.25, 0.3, 0.2, 0.35)]


def _side_inputs(tokens=20, text=5, dim=48):
    from comfy.ldm.flux.layers import ModulationOut

    generator = torch.Generator().manual_seed(4)
    rand = lambda *shape: torch.randn(*shape, generator=generator)
    modulation = lambda: tuple(ModulationOut(*(rand(1, 1, dim) for _ in range(3))) for _ in range(2))
    return dict(
        x=rand(1, tokens, dim), control_context=rand(1, tokens, 260),
        encoder_hidden_states=rand(1, text, dim),
        temb_mod_params_img=modulation(), temb_mod_params_txt=modulation(),
    )


def test_side_model_residuals_do_not_share_storage(side_model):
    residuals = side_model.forward_control(**_side_inputs())

    assert len(residuals) == 4
    assert len({r.untyped_storage().data_ptr() for r in residuals}) == 4
    assert all(r.untyped_storage().nbytes() == r.numel() * r.element_size() for r in residuals)


def test_last_block_skips_only_its_unused_text_output(side_model):
    blocks = side_model.control_transformer_blocks
    assert [block.updates_text for block in blocks] == [True, True, True, False]

    ran = []
    for index, block in enumerate(blocks):
        for layer in (block.ff_context, block.attn.to_add_out):
            layer.register_forward_hook(lambda *_, index=index: ran.append(index))
    skipped = side_model.forward_control(**_side_inputs())
    assert ran == [0, 0, 1, 1, 2, 2]

    blocks[-1].updates_text = True
    complete = side_model.forward_control(**_side_inputs())
    assert all(torch.equal(a, b) for a, b in zip(skipped, complete))


class _Control:
    """Returns fixed residuals and reports how many earlier ones are still alive."""

    alive = []

    def __init__(self, seed, dtype):
        generator = torch.Generator().manual_seed(seed)
        self.source = [torch.randn(1, 12, 8, generator=generator).to(dtype) for _ in range(4)]
        self.alive_before = None

    def execute_side_branch(self, request, **_):
        self.alive_before = sum(ref() is not None for ref in self.alive)
        residuals = [r.clone() for r in self.source]
        self.alive.extend(weakref.ref(r) for r in residuals)
        return residuals

    def note_diagnostic_sidebranch(self, *_):
        pass

    def note_diagnostic_injection(self, **_):
        pass


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("strengths", STRENGTHS)
def test_accumulation_is_exact_and_releases_each_branch(jlc, monkeypatch, strengths, dtype):
    hooks = jlc("jlc_flux2_controlnet.hooks")
    monkeypatch.setattr(_Control, "alive", [])
    controls = [_Control(seed, dtype) for seed in range(len(strengths))]
    requests = [{"control": c, "strength": s} for c, s in zip(controls, strengths)]
    # Four trailing image tokens have no residual.
    image = torch.randn(1, 16, 8, generator=torch.Generator().manual_seed(99)).to(dtype)

    totals = {"executed": False, "participants": [], "blocks": [None] * 4}
    args = {"img": image, "txt": None, "vec": None, "pe": None}
    hooks._run_side_branches_once(requests, totals, args)
    # Only the running totals outlive a branch.
    assert [c.alive_before for c in controls] == [0] + [4] * (len(controls) - 1)

    for index, block in enumerate(hooks.CONTROL_LAYERS):
        # Reference arithmetic of v1.2.2.
        expected = image.clone()
        if len(controls) == 1:
            expected[:, :12].add_(controls[0].source[index], alpha=strengths[0])
        else:
            combined = controls[0].source[index].clone()
            if strengths[0] != 1.0:
                combined.mul_(strengths[0])
            for control, strength in zip(controls[1:], strengths[1:]):
                combined.add_(control.source[index], alpha=strength)
            expected[:, :12].add_(combined)

        out = hooks._apply_block_residuals(block, {"img": image.clone()}, totals)
        assert torch.equal(out["img"], expected)
        assert sum(ref() is not None for ref in _Control.alive) == 3 - index
