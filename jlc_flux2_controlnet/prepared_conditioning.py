"""CPU storage owned by one native sampling invocation.

Cloned native sampler options carry exact-key detached unexpanded CPU values.
Per-invocation and aggregate process admission is capped at 128 MiB and 64
requests; reservations are released in finally. Persistent admission or
eviction is independent.

Project: JLC Flux2 ControlNet (https://github.com/Damkohler/JLC-Flux2-ControlNet).
Concept and implementation by J. L. Córdova, with development assistance from
ChatGPT (OpenAI). ComfyUI interoperability: https://github.com/comfyanonymous/ComfyUI.
Copyright (c) 2026 J. L. Córdova. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from threading import Lock

import torch

from .constants import EXPECTED_FLUX2_LATENT_CHANNELS

WORKING_SET_KEY = "jlc_flux2_controlnet.sampler_prepared"
HINT = "hint"
INPAINT = "inpaint"

_MAX_BYTES = 128 * 1024**2
_MAX_REQUESTS = 64
_budget_lock = Lock()
_reserved_bytes = 0
_reserved_requests = 0


class PreparedConditioning:
    """Store complete request keys and independent, unexpanded CPU values.

    Native options clones copy the handle by reference. Closing it empties every
    such view of the invocation, including those held by an exception traceback.
    The process budget includes reservations for preparation in flight.
    """

    def __init__(self, model_options, geometry):
        self.owner_options_id = id(model_options)
        self.geometry = geometry
        self.started = False
        self.closed = False
        self.payload_bytes = 0
        self._values = {}

    @property
    def request_count(self):
        return len(self._values)

    def stage(self, family, key, estimate, prepare, storage_dtype=None):
        """Prepare once within budget. A load returns tensors and optional admission."""
        global _reserved_bytes, _reserved_requests
        identity = family, key
        if self.closed or identity in self._values:
            return
        with _budget_lock:
            if (
                estimate <= 0
                or self.payload_bytes + estimate > _MAX_BYTES
                or self.request_count >= _MAX_REQUESTS
                or _reserved_bytes + estimate > _MAX_BYTES
                or _reserved_requests >= _MAX_REQUESTS
            ):
                return
            _reserved_bytes += estimate
            _reserved_requests += 1

        retained = 0
        try:
            values, admit = prepare()
            actual = sum(
                value.numel() * (
                    value.element_size() if storage_dtype is None
                    else torch.finfo(storage_dtype).bits // 8
                )
                for value in values
            )
            if not 0 < actual <= estimate:
                return
            copies = tuple(
                value.detach().to(
                    device="cpu", dtype=storage_dtype or value.dtype,
                    memory_format=torch.contiguous_format, copy=True,
                )
                for value in values
            )
            storage_bytes = sum(value.untyped_storage().nbytes() for value in copies)
            if storage_bytes > estimate:
                return
            self._values[identity] = copies
            del copies
            self.payload_bytes += storage_bytes
            retained = storage_bytes
            if admit is not None:
                admit()
        finally:
            with _budget_lock:
                _reserved_bytes -= estimate - retained
                if not retained:
                    _reserved_requests -= 1

    def supports(self, family, x_noisy):
        return (
            not self.closed
            and x_noisy.ndim == 4
            and not x_noisy.is_nested
            and x_noisy.shape[1] == EXPECTED_FLUX2_LATENT_CHANNELS
            and tuple(x_noisy.shape[-2:]) == self.geometry
            and any(kind == family for kind, _ in self._values)
        )

    def copy_to(self, family, key, *, device, dtype):
        values = self._values.get((family, key))
        if values is None:
            return None
        copies = []
        try:
            for value in values:
                copies.append(value.to(device=device, dtype=dtype, copy=True))
            return tuple(copies)
        finally:
            # Do not let an exception traceback hold the retained CPU storage.
            del values, value

    def close(self):
        global _reserved_bytes, _reserved_requests
        with _budget_lock:
            _reserved_bytes -= self.payload_bytes
            _reserved_requests -= self.request_count
            self._values.clear()
            self.payload_bytes = 0
            self.closed = True
