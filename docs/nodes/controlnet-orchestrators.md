# ControlNet Orchestrators

## JLC Flux2 ControlNet Orchestrator

Serialized identifier: `JLCFlux2ControlNetOrchestrator`

**Status:** Stable

The Orchestrator builds one flat composed control from one to four independently configured branches and attaches it to one conditioning stream. Both variants deliver native preparation hooks through conditioning. Eligible hints prepare automatically before native joint model loading using actual sampling geometry. Ordinary qualifying workflows require no extra LATENT wiring or dedicated prep branch.

### Required inputs

| Input | Type | Default | Notes |
|---|---|---:|---|
| `controlnet` | `JLC_FLUX2_CONTROLNET` | — | One Loader output shared by all slots. |
| `conditioning` | CONDITIONING | — | Must contain no existing ControlNet. |
| `vae` | VAE | — | Shared by all branches. |
| `control_image_1` | IMAGE | — | Required. |
| `slot_count` | INT | `4` | Authoritative range `1–4`. |
| `strength_1` | FLOAT | `0.5` | Range `0.0–2.0`. |
| `start_percent_1` | FLOAT | `0.0` | Range `0.0–1.0`. |
| `end_percent_1` | FLOAT | `1.0` | Range `0.0–1.0`. |
| `diagnostics` | BOOLEAN | `true` | Console diagnostics. |

### Optional branch inputs

Slots 2–4 each expose:

- `control_image_N`;
- `strength_N`, default `0.5`;
- `start_percent_N`, default `0.0`;
- `end_percent_N`, default `1.0`.

The frontend hides slots above `slot_count`; the backend also ignores stale hidden values.

### Optional advisory input (both variants)

| Input | Type | Default | Purpose |
|---|---|---|---|
| `sampling_latent` | LATENT | Unconnected | Supplies advisory sampling geometry for optional node-local persistent-cache warming. |

If used, connect the same input latent used by the sampler. The node extracts positive spatial width and height from non-nested rank-4 FLUX.2 `samples` with 128 channels. Malformed or unsupported input is ignored. The value is advisory, and actual runtime geometry and full cache identity remain authoritative. The node warms eligible configured hints with their connected VAE (zero-strength branches are skipped and equivalent requests deduplicated). The Adapter can inherit the geometry and warm the upgraded host's hint and inpaint context using its final VAE. Persistent admission is optional for inference.

```text
Empty Flux2 Latent
    ├── sampler latent_image
    └── Orchestrator sampling_latent (optional)
```

See [automatic, advisory, explicit and fallback preparation](../guides/latent-caching.md#automatic-advisory-explicit-and-fallback-preparation).

### Outputs

| Output | Type | Purpose |
|---|---|---|
| `conditioning` | CONDITIONING | Conditioning carrying the composed control. |
| `vae` | VAE | Passthrough for downstream adapter/cache wiring. |
| `control_image_1` … `control_image_4` | IMAGE | Active connected image passthroughs. Inactive or unconnected outputs return `None`. |

The image passthroughs are useful for cache-preparation branches and workflow routing.

## JLC Flux2 ControlNet Orchestrator Advanced

Serialized identifier: `JLCFlux2ControlNetOrchestratorAdvanced`

**Status:** Stable

The Advanced variant accepts `positive` and `negative` in place of `conditioning` and attaches the same composed-control object to both. All other inputs, defaults, branch controls and optional `sampling_latent` match the Basic variant.

### Outputs

- `positive`
- `negative`
- `vae`
- `control_image_1` through `control_image_4`

## Clean-conditioning rule

Both variants reject conditioning that already contains a ControlNet. Valid placement is directly after text/reference conditioning.

This prevents accidental mixing of recursive and flat ownership models.

## Slot and branch rules

- Slot 1 cannot be absent.
- Optional `None` slots are omitted.
- `slot_count` is clamped to `1–4`.
- Every active branch gets its own configured shallow copy.
- Children have `previous_controlnet = None`.
- The composite owns the single injection hook.
- All active children share one model-patcher owner.
- A zero-strength branch does not contribute or stage the side model.

## Inpaint-host implication

When either stable Inpaint Adapter is placed downstream, the first branch with nonzero strength becomes the single host for shared inpaint context. If all strengths are zero, the first child is selected but bypassed. Branch order should therefore be deliberate. See [In/Out-Paint Adapter Nodes](in-out-paint-adapter-experimental.md) and [composition boundaries](../guides/multi-controlnet-composition.md#composition-and-sampler-boundaries).


---

[Documentation home](../README.md) · [Project README](../../README.md)
