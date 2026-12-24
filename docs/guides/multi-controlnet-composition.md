# Multi-ControlNet Composition

## Why the Orchestrator exists

ComfyUI's conventional ControlNet Apply pattern can form a recursive `previous_controlnet` chain. JLC Flux2 ControlNet preserves that conventional behavior in the single Apply nodes, but provides a separate **flat non-recursive Orchestrator** for the validated multi-ControlNet path.

The Orchestrator creates one configured child per active slot, evaluates each child independently against the same native FLUX.2 forward state, and combines the resulting residual requests before one shared injection path.

## Flat ownership model

Each child owns its own:

- control image;
- strength;
- start and end percentages;
- encoded hint-latent cache state;
- diagnostic state;
- shallow configured ControlNet copy.

All children share:

- one lazy checkpoint owner;
- one compact side-model weight set;
- one ComfyUI `CoreModelPatcher`;
- one connected VAE;
- the normal ComfyUI model-management lifecycle.

The side-model weights are not duplicated for every branch.

## Slot contract

The stable Orchestrator supports one to four slots.

- Slot 1 is required.
- Slots 2–4 are optional.
- `slot_count` is authoritative.
- Hidden or stale workflow connections above `slot_count` are ignored.
- Empty optional slots are omitted.
- Later slots are not promoted to replace a missing earlier slot.
- Branch order is retained for diagnostics, cache identity, and inpaint-host selection.

A required slot receiving `None` produces a clear error. A disabled auxiliary-wrapper output should therefore be disconnected or enabled.

## Clean-conditioning requirement

The Orchestrator must receive conditioning that has no existing ControlNet object. Valid upstream sources include:

- text conditioning;
- Flux guidance metadata;
- the JLC Flux2 Reference Image Orchestrator.

Do not place an Apply node before or after the Orchestrator in the same conditioning chain.

## Strength and timing

Each branch has independent:

- `strength` from `0.0` to `2.0`;
- `start_percent` from `0.0` to `1.0`;
- `end_percent` from `0.0` to `1.0`.

`start_percent` must not exceed `end_percent`.

Strength is applied when residuals are injected. A branch at exact zero strength is an exact side-model bypass. This can be useful for A/B testing, but the required control-image input must still be valid.

## Residual injection

The compact side model produces four residual tensors. Since Release 1.0.0 the established native injection targets have been FLUX.2 double blocks:

```text
0, 2, 4, 6
```

For multiple branches, the residual at each target block is the weighted sum of the active child residuals. The composition wrapper owns the shared hook, and children are detached from recursive chaining.

## Apply versus Orchestrator

Use **JLC Flux2 ControlNet Apply** when:

- only one branch is needed;
- conventional chaining behavior is deliberately desired;
- an existing conditioning control should be retained as `previous_controlnet`.

Use **JLC Flux2 ControlNet Orchestrator** when:

- one to four JLC FLUX.2 branches should share one side model;
- branch behavior should be flat and inspectable;
- either stable Inpaint Adapter may be added downstream.

Use an **Advanced** variant when separate positive and negative conditioning streams must receive the same configured control object.

## Automatic preparation and optional geometry

The same supported dense BF16 and mixed FP8/BF16 Loader object supplies either Apply or Orchestrator. Both variants of each attach native preparation hooks through conditioning. Eligible ControlNet hints prepare using actual geometry before native joint model loading. Reference images are encoded or reused upstream by the Reference Image Orchestrator. When an Inpaint Adapter upgrades the first active host, its eligible inpaint context and hint use the final Adapter VAE at the sampler boundary.

Ordinary qualifying graphs need no additional LATENT wire, manual preparation branch or special sampler. Both Orchestrators also expose optional `sampling_latent` for advisory warming of the persistent cache. Connect the same input latent used by the sampler when that optional behavior is desired. Actual sampling geometry and key remain authoritative. See the [Orchestrator node reference](../nodes/controlnet-orchestrators.md) and [automatic preparation eligibility](latent-caching.md#automatic-preparation-eligibility).

## Composition and sampler boundaries

- Conventional Apply chaining preserves previous-control ownership; recognized JLC roots and previous chains can participate in automatic discovery. A foreign root may hide JLC predecessors. Distinct hook groups can register the diffusion wrapper more than once in one sampler run, for example with two Loaders in one chain or separate Orchestrators on positive and negative conditioning. The outermost wrapper claims all requests, so each branch still runs and injects once. Use the established standalone or flat pattern; mixed topologies such as Apply after a composed control are not generally qualified. Upgrading a standalone chained Apply detaches its previous chain.
- Regional conditioning defers affected controls from sampler-local preparation. Non-singleton source hint batches use the established runtime broadcasting and cache path. Inpaint may qualify independently. Native grouped CFG can have an existing compatibility limit when singleton control context meets a grouped diffusion batch of two with reference padding. Source-batch eligibility does not guarantee arbitrary output latent batches.
- The supported native sampler/guider, actual latent geometry and wrapper guards are described in the [automatic preparation eligibility table](latent-caching.md#automatic-preparation-eligibility). Foreign sampler wrappers or native diffusion-model multigpu cloning make the sampler-local path ineligible. Qualified split routing with CLIP separate from a single diffusion device is distinct from diffusion-model cloning.
- For otherwise-supported inference, a deferred or unmatched automatic request uses the established runtime fallback. Some configurations also fail existing inference geometry or conditioning validation. No new arbitrary mixed-topology support is implied.

## Practical control balancing

A useful build order is:

1. Enable the primary structural control alone.
2. Establish a stable strength and full or nearly full timestep range.
3. Add one auxiliary branch at low strength.
4. Limit dense controls to early sampling when possible.
5. Compare changes at a fixed seed.
6. Add a third or fourth branch only after the two-branch result is stable.

OpenPose/DWPose is generally a forgiving primary branch for the inpaint path. Depth, luminance, color, and similar dense controls may compete strongly with prompt, reference, or editable-region guidance.


---

[Documentation home](../README.md) · [Project README](../../README.md)
