"""Shared constants for the JLC Flux2 ControlNet integration.

Shared FLUX.2 channel and residual-layer contracts, native hook keys, logging
prefix and preparation revisions.

Project: JLC Flux2 ControlNet (https://github.com/Damkohler/JLC-Flux2-ControlNet).
Concept and implementation by J. L. Córdova, with development assistance from
ChatGPT (OpenAI) and Claude Code (Anthropic). ComfyUI interoperability: https://github.com/comfyanonymous/ComfyUI.
Copyright (c) 2026 J. L. Córdova. MIT License.
SPDX-License-Identifier: MIT
"""

PROJECT_LOG_PREFIX = "[JLC Flux2 ControlNet]"
REQUESTS_KEY = "jlc_flux2_controlnet_requests"
WRAPPER_KEY = "jlc_flux2_controlnet.execute_only"
CONTROL_LAYERS = (0, 2, 4, 6)
EXPECTED_CONTROL_INPUT_CHANNELS = 260
EXPECTED_FLUX2_LATENT_CHANNELS = 128
EXPECTED_FLUX2_PATCH_SIZE = 1
EXPECTED_MASK_CHANNELS = 4
