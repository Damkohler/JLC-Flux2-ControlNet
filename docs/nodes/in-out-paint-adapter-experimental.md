<a name="inout-paint-adapter-nodes--experimental"></a>

# In/Out-Paint Adapter Nodes

<a name="jlc-flux2-controlnet-inpaint-adapter---experimental"></a>

## JLC Flux2 ControlNet Inpaint Adapter

Serialized identifier: `JLCFlux2ControlNetInpaintAdapter`

**Status:** Stable

### Inputs

| Input | Type | Default | Purpose |
|---|---|---:|---|
| `conditioning` | CONDITIONING | — | Must already contain a JLC Apply or Orchestrator control. |
| `vae` | VAE | — | Authoritative final VAE for host hint and masked-source encoding. |
| `image` | IMAGE | — | Source/edit canvas. |
| `mask` | MASK | — | White/edit; black/retain guidance. |
| `diagnostics` | BOOLEAN | `true` | Enables runtime logging. |

### Outputs

- `conditioning`
- `vae`

<a name="jlc-flux2-controlnet-inpaint-adapter-advanced---experimental"></a>

## JLC Flux2 ControlNet Inpaint Adapter Advanced

Serialized identifier: `JLCFlux2ControlNetInpaintAdapterAdvanced`

**Status:** Stable

The Advanced node retains the other Basic inputs and defaults and replaces the single conditioning input with:

- `positive`;
- `negative`.

It returns:

- `positive`;
- `negative`;
- `vae`.

When positive and negative streams share the same input control object, the upgraded mask-aware object is shared by identity.

## Placement rule

The adapter must be downstream of:

- JLC Flux2 ControlNet Apply; or
- JLC Flux2 ControlNet Orchestrator.

It rejects clean text conditioning and unsupported ControlNet object types.

## Upgrade behavior

For a standalone Apply object, the adapter upgrades that configured control to `JLCFlux2InpaintControl` while retaining its hint, strength, range, lazy model owner, and native residual-injection hook. The final Adapter VAE replaces the host VAE for both hint and masked-source encoding. An upgrade of a chained standalone Apply detaches its previous chain; use a standalone control or a flat Orchestrator for the established inpaint pattern.

For a composed object:

1. determine the first nonzero-strength child (if all are zero, select the first child, which is bypassed);
2. upgrade that child with the shared inpaint context;
3. copy other children as ordinary controls;
4. create a new flat composed owner with one shared injection hook.

No recursive `previous_controlnet` chain is created.

## Mask/image validation

The node first verifies that IMAGE and MASK agree spatially. Full target-canvas validation occurs later when active sampling geometry is known. Use positive, equal or singleton-compatible source batches, exact dimensions implied by the sampler's clean/empty FLUX.2 latent and effective VAE compression. Existing native grouped-CFG and batching limits still apply; see [composition boundaries](../guides/multi-controlnet-composition.md#composition-and-sampler-boundaries).

The canonical input name is `image`. The earlier experimental `edit_canvas_image` alias is not retained.

## Cache integration

Eligible host hints and inpaint context prepare automatically before native joint model loading with the final Adapter VAE. If the invocation-local result is unavailable, a matching persistent CPU entry or ordinary inline preparation supplies context. An inherited optional Orchestrator sampling geometry may warm the upgraded host hint and context earlier; explicit preparation is optional. See [Inpaint Context Preparation and Caching](../guides/inpaint-context-cache-experimental.md) for the full lifetime/geometry contract.

<a name="experimental-limitations"></a>

## Known visual and geometry limitations

- hard mask threshold at >= 0.5, with white as editable and black as retain guidance;
- seed-variable edge artifacts;
- no expansion or feathering controls;
- only one host branch receives inpaint context;
- additional controls are full-frame and may imprint into editable areas;
- exact image, mask, and canvas geometry is required;
- successful computational preparation does not guarantee pixel-exact preservation, seamless boundaries or a particular visual result.


---

[Documentation home](../README.md) · [Project README](../../README.md)
