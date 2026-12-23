# ControlNet Loader and Apply Nodes

## JLC Flux2 ControlNet Loader

Serialized identifier: `JLCFlux2ControlNetLoader`

**Status:** Stable

The Loader resolves a checkpoint from `ComfyUI/models/controlnet/` and returns an unconditioned `JLC_FLUX2_CONTROLNET` base object.

### Input

| Input | Type | Purpose |
|---|---|---|
| `controlnet_name` | dropdown | Selects a checkpoint from ComfyUI's ControlNet model folder. |

### Output

| Output | Type | Purpose |
|---|---|---|
| `controlnet` | `JLC_FLUX2_CONTROLNET` | Reusable base object for Apply or Orchestrator nodes. |

### Runtime behavior

Loader execution creates a small deferred checkpoint handle. The checkpoint is read and the compact side model is constructed when ComfyUI gathers sampling models. Shallow configured copies share the same handle and `CoreModelPatcher`.

The unified Loader introduced in Release 1.1.0 supports dense BF16 and mixed FP8/BF16 checkpoints. Checkpoint representation is detected automatically; downstream Apply and Orchestrator nodes receive the same `JLC_FLUX2_CONTROLNET` abstraction in either case.

The loader validates the compact Union architecture, including the 260-channel input and contiguous control-block indices. It does not globally replace the FLUX.2 model.

The model dropdown is filtered from safetensors header information so that only checkpoints matching the supported FLUX.2 Fun ControlNet architecture are exposed. For mixed-precision checkpoints, the backend validates the quantization metadata, FP8 weights, scale tensors, and ComfyUI-native quantized-module descriptors before materializing the model.

## JLC Flux2 ControlNet Apply

Serialized identifier: `JLCFlux2ControlNetApplyDiagnostic`

**Status:** Stable

Apply configures one ControlNet branch and attaches it to one conditioning stream.

### Inputs

| Input | Type | Default | Notes |
|---|---|---:|---|
| `controlnet` | `JLC_FLUX2_CONTROLNET` | — | Output of the Loader. |
| `conditioning` | CONDITIONING | — | May already contain a conventional previous ControlNet. |
| `vae` | VAE | — | Used to encode the control image. |
| `control_image` | IMAGE | — | Required; `None` is rejected. |
| `strength` | FLOAT | `0.75` | Range `0.0–2.0`. |
| `start_percent` | FLOAT | `0.0` | Range `0.0–1.0`. |
| `end_percent` | FLOAT | `1.0` | Range `0.0–1.0`. |
| `diagnostics` | BOOLEAN | `true` | Enables console validation messages. |

### Output

| Output | Type |
|---|---|
| `conditioning` | CONDITIONING |

Apply copies the base object, attaches the hint and VAE, and preserves any existing control as `previous_controlnet`. This is the conventional chained path. Use the Orchestrator for flat multi-branch composition.

Exact `strength = 0` bypasses side-model execution, but the required image must still be present.

## JLC Flux2 ControlNet Apply Advanced

Serialized identifier: `JLCFlux2ControlNetApplyAdvanced`

**Status:** Stable

Advanced Apply configures ControlNet objects for positive and negative conditioning, sharing one configured object where the previous-control identity matches.

### Inputs

The inputs match Apply, except that `positive` and `negative` replace the single `conditioning` input.

### Outputs

| Output | Type |
|---|---|
| `positive` | CONDITIONING |
| `negative` | CONDITIONING |

Positive and negative entries with the same previous control share one configured JLC control object and therefore one branch cache, matching native advanced ownership semantics.

## Automatic preparation and compatibility

Both Apply variants attach conditioning-delivered native lifecycle hooks. Eligible ControlNet hints prepare using actual sampling geometry before native joint model loading, independently of persistent cache admission. Existing Apply sockets are unchanged. A normal qualifying workflow needs no additional LATENT connection, separate setup branch, special sampler or manual cache operation. See [automatic preparation and caching](../guides/latent-caching.md) for eligibility, temporary storage, persistent reuse and runtime fallback.

Conventional Apply chaining with recognized JLC previous controls using a shared loaded side model remains supported along its established path. Foreign roots can obscure JLC predecessors from automatic discovery. An Orchestrator requires clean conditioning, and upgrading a standalone Apply with the Inpaint Adapter detaches its previous chain. Prefer the standalone Apply or flat Orchestrator pattern for an inpaint host. See [composition and sampler boundaries](../guides/multi-controlnet-composition.md#composition-and-sampler-boundaries) for regional, grouped-CFG, source-batch and mixed-chain limitations.

## Validation rules

- `start_percent` must be less than or equal to `end_percent`.
- `control_image` must be a real image tensor.
- Control images are expected in ComfyUI IMAGE layout.
- The connected VAE must be compatible with FLUX.2.
- For one-to-four flat JLC branches, use an Orchestrator rather than chaining Apply nodes.


---

[Documentation home](../README.md) · [Project README](../../README.md)
