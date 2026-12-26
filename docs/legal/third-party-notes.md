# Third-Party Reference Notes

The compact model structure and expected mask-aware/control mathematics were informed by public reference work associated with Alibaba VideoX-Fun's FLUX.2 ControlNet implementation and the Flux2Fun ComfyUI experiment.

The referenced VideoX-Fun source identifies its own upstream Diffusers and Black Forest Labs references and licensing information in source headers. Users and distributors should review the current upstream repositories and model-distribution terms directly before redistributing code or model weights.

Developed by **J. L. Córdova**, with research and implementation assistance from **OpenAI ChatGPT** and **Anthropic Claude Code**, as credited in the [project acknowledgments](../../README.md#acknowledgments). The original [technical paper preview](../JLC_Flux2_ControlNet_Technical_Paper_preview.pdf) retains the earlier references and should be read in its historical context.

## Upstream and model references

- [ComfyUI contributors](https://github.com/Comfy-Org/ComfyUI), native FLUX.2 and model-management integration. The demonstrated native v1.2.0 qualification reference is [v0.48.2, d17e3b67206f516a278a7b4b22bd312cdb0ec2ca](https://github.com/Comfy-Org/ComfyUI/commit/d17e3b67206f516a278a7b4b22bd312cdb0ec2ca). See [Installation](../getting-started/installation.md#comfyui-compatibility-and-qualified-environment) for the distinction between the declared minimum and tested compatibility.
- [Alibaba-PAI FLUX.2-dev Fun ControlNet Union](https://huggingface.co/alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union), original compact ControlNet model repository.
- [AIGC Apps / Alibaba contributors, VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun), public model implementation reference.
- [Bryan McGuire, Flux2Fun ComfyUI experiment](https://github.com/bryanmcguire/comfyui-flux2fun-controlnet), public ComfyUI reference.
- [Black Forest Labs FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev), base model family.
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers), upstream reference acknowledged in VideoX-Fun.
- [JLC mixed FP8/BF16 Union-2602 derivative](https://huggingface.co/Damkohler/FLUX.2-dev-Fun-Controlnet-Union-2602-JLC-FP8), independent mixed-precision model distribution derived from Alibaba-PAI's Union-2602 checkpoint. Consult its model card, checksum, attribution and distribution terms.

## Software and model distribution

JLC Flux2 ControlNet:

- implements its own ComfyUI-native integration strategy;
- does not import the reference projects at runtime;
- does not install a global FLUX.2 monkey patch;
- does not bundle ControlNet, FLUX.2, text-encoder, VAE, or LoRA weights;
- releases the source in this repository under the [MIT License](../../LICENSE).

Model files remain governed by the licenses and terms of their original publishers and distributors. The repository MIT License does not relicense third-party model weights.

This note is an attribution and release-review aid, not legal advice.

---

[Documentation home](../README.md) · [Project README](../../README.md)
