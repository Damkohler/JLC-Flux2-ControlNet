"""
JLC Conditional Save Image
--------------------------

- JLC Flux2 ControlNet
  - This node is part of the **JLC Flux2 ControlNet** package developed
    by **J. L. Córdova**.

  - Repository
    https://github.com/Damkohler/JLC-Flux2-ControlNet

- Node Purpose
  - The **JLC Conditional Save Image** node is an execution-gated image output
    sink for mutually exclusive ComfyUI workflow branches.

  - It is packaged as a practical **companion** to the JLC Flux2 cache-prep
    nodes. A single BOOLEAN control can select between a cache-preparation
    branch and a normal inference-image branch, while this node both:
        • requests only the selected lazy image input
        • saves only in the configured Boolean state(s)

- Workflow Role
  - This node replaces the pattern of:
        • external image Switch
        • separate conditional save sink

  - Typical Flux2 workflow with explicit cache preparation:

        switch = TRUE  -> request final inference image branch
        switch = FALSE -> request cache-prep / proof branch

    with the Conditioning Cache Prep node's `cache_set` output connected
    to `switch`, and:
        • `image_on_true` connected to the final inference image branch
        • `image_on_false` connected to the cache-prep / proof branch
        • `save_when="TRUE"` (default) so only the inference image is written

  - When the currently selected branch should not be saved, the node still
    requests that branch so its side effects can occur, but it returns without
    writing a PNG.

- Saving Contract
  - Relative destinations remain confined to ComfyUI's configured output.
    Explicit absolute local destinations may select a different directory; the resolved
    selected directory then bounds filename and final-file validation.

  - PNG workflow metadata is preserved unless ComfyUI metadata saving is
    disabled.

  - PNG compression is lossless:
        • 0 = no compression / fastest / largest
        • 9 = strongest compression / slower / smallest

- Attribution & License
  - Concept and implementation by **J. L. Córdova**
    with development assistance from **ChatGPT (OpenAI)**.

  - Built for interoperability with:
    https://github.com/comfyanonymous/ComfyUI

  - Copyright (c) 2026 J. L. Córdova
  - Released under the **MIT License**.

- Current Behavior
  - Relative destinations must canonically resolve inside the configured output
    root; explicit absolute local destinations may select an external directory.
    Native filename tokens and exclusive file creation
    are retained. Path-based checks have residual limits under concurrent
    filesystem mutation.
  - SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from ..jlc_flux2_controlnet_versions import JLC_FLUX2_CONTROLNET_VERSION

import json
import os
from pathlib import Path, PureWindowsPath
import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
from comfy.cli_args import args


MANIFEST = {
    "name": "JLC Conditional Save Image",
    "version": JLC_FLUX2_CONTROLNET_VERSION,
    "author": "J. L. Córdova",
    "description": (
        "Execution-gated PNG output node with two lazy branch-image inputs and "
        "one shared BOOLEAN selector. Packaged as a companion to the JLC Flux2 "
        "cache-prep nodes so a single control can choose the active branch "
        "while only configured Boolean states write PNG files."
        " Relative destinations stay within the configured output root; explicit "
        "absolute local destinations may select a different directory. Native filename "
        "tokens and exclusive file creation "
        "are retained. Path-based checks have residual limits under concurrent "
        "filesystem mutation."
    ),
    "base_package_version": JLC_FLUX2_CONTROLNET_VERSION,
    "role": "cache_prep_companion",
    "status": "stable",
    "license": "MIT",
    "node_ids": (
        "JLCConditionalSaveImage",
    ),
}


_SAVE_WHEN_VALUES = ("FALSE", "TRUE", "BOTH", "NONE")


def _ordinary_path(path: str) -> str:
    """Normalize ordinary extended-length DOS and UNC paths on Windows."""
    if os.name != "nt":
        return path
    path = path.replace("/", "\\")
    if path.startswith("\\\\?\\"):
        extended = path[4:]
        if extended.upper().startswith("UNC\\"):
            return "\\\\" + extended[4:]
        if len(extended) >= 3 and extended[0].isascii() and extended[0].isalpha() and extended[1:3] == ":\\":
            return extended
    return path


def _validate_path_form(path: str) -> None:
    """Reject ambiguous Windows roots and device namespace paths."""
    if "\0" in path:
        raise ValueError("Output paths must not contain null bytes.")
    if os.name != "nt":
        return

    windows_path = path.replace("/", "\\")
    drive, tail = os.path.splitdrive(windows_path)
    if windows_path.startswith(("\\\\?\\", "\\\\.\\")):
        raise ValueError("Windows device namespace output paths are not supported.")
    if drive.startswith("\\\\"):
        server_share = drive[2:].split("\\")
        if len(server_share) != 2 or not all(server_share):
            raise ValueError("An absolute UNC destination must identify a server and share.")
    elif (drive and not tail.startswith("\\")) or (not drive and tail.startswith("\\")):
        raise ValueError("Windows output paths must be relative or fully qualified absolute paths.")


def _validate_path_components(path: str) -> None:
    """Reject Windows aliases, reserved names and alternate data streams."""
    _validate_path_form(path)
    if os.name != "nt":
        return

    _, tail = os.path.splitdrive(path.replace("/", "\\"))
    for part in tail.split("\\"):
        if part in ("", ".", ".."):
            continue
        reserved = (
            os.path.isreserved(part) if hasattr(os.path, "isreserved")
            else PureWindowsPath(part).is_reserved()
        )
        if (
            part.endswith((" ", "."))
            or any(character in '<>:"|?*' or ord(character) < 32 for character in part)
            or reserved
        ):
            raise ValueError("Output paths must use ordinary Windows file and directory names.")


def _canonical_path(path: str) -> str:
    """Resolve links, allowing only genuinely missing trailing components."""
    current = os.path.abspath(_ordinary_path(path))
    missing = []
    while True:
        try:
            resolved = os.path.realpath(current, strict=True)
        except FileNotFoundError:
            # A dangling link is an existing entry, not a missing directory.
            if os.path.lexists(current):
                raise ValueError("An output path contains an unresolved filesystem link.")
            parent, name = os.path.split(current)
            if not name:
                raise
            missing.append(name)
            current = parent
        else:
            return os.path.join(_ordinary_path(resolved), *reversed(missing))


def _inside_output(root: str, path: str) -> str:
    """Resolve a destination against the chosen canonical save boundary."""
    if os.name == "nt":
        drive, _ = os.path.splitdrive(path)
        root_drive, _ = os.path.splitdrive(root)
        if drive.startswith("\\\\") and os.path.normcase(drive) != os.path.normcase(root_drive):
            raise ValueError("UNC destinations must stay within the selected save share.")
    resolved = _canonical_path(path)
    root_parts = Path(root).parts
    resolved_parts = Path(resolved).parts
    # Existing components have their filesystem spelling after realpath.
    # Compare the components exactly (except the volume anchor) so a
    # case-sensitive Windows directory cannot be confused with a sibling.
    inside = (
        os.path.normcase(resolved_parts[0]) == os.path.normcase(root_parts[0])
        and resolved_parts[1:len(root_parts)] == root_parts[1:]
    )
    if not inside:
        raise ValueError("The save destination must resolve inside the selected save boundary.")
    return resolved


def _lexically_inside(root: str, path: str) -> bool:
    """Identify paths apparently under a root before filesystem-link resolution."""
    root = os.path.normcase(os.path.abspath(root))
    path = os.path.normcase(os.path.abspath(path))
    try:
        return os.path.commonpath((root, path)) == root
    except ValueError:
        return False


def _resolve_output_directory(output_folder: str, configured_root: str) -> tuple[str, str]:
    """Return (canonical boundary, destination) without creating directories."""
    apparent_root = os.path.abspath(_ordinary_path(configured_root))
    output_root = _canonical_path(apparent_root)
    raw = _ordinary_path(
        os.path.expandvars(os.path.expanduser(str(output_folder or "output").strip())) or "output"
    )
    _validate_path_components(raw)
    if os.path.isabs(raw):
        if ".." in raw.replace("\\", "/").split("/"):
            raise ValueError("An absolute output destination must not contain parent traversal.")
        # A spelling under the configured output (including an operator alias)
        # must not escape it through an existing symlink or junction.
        if _lexically_inside(apparent_root, raw) or _lexically_inside(output_root, raw):
            return output_root, _inside_output(output_root, raw)
        # Retain the existing protection against contacting an unrelated UNC
        # share supplied by a workflow. Explicit external local drive paths
        # do not require an additional server setting.
        if os.name == "nt" and os.path.splitdrive(raw)[0].startswith("\\\\"):
            raise ValueError("External UNC shares are not supported; use a local absolute path or the configured output share.")
        # An explicitly selected external directory supplies its own boundary.
        # It is not an authorization sandbox for untrusted workflows.
        target = _canonical_path(raw)
        return target, target

    normalized = raw.replace("\\", "/").strip("/")
    if normalized.lower() in {"", ".", "output"}:
        target = output_root
    else:
        if normalized.lower().startswith("output/"):
            normalized = normalized[len("output/") :]
        target = os.path.join(output_root, normalized)
    return output_root, _inside_output(output_root, target)


def _format_filename_prefix(prefix: str, width: int, height: int) -> str:
    """Apply native get_save_image_path tokens once, before path validation."""
    if "%" not in prefix:
        return prefix
    now = time.localtime()
    values = {
        "%width%": str(width),
        "%height%": str(height),
        "%year%": str(now.tm_year),
        "%month%": str(now.tm_mon).zfill(2),
        "%day%": str(now.tm_mday).zfill(2),
        "%hour%": str(now.tm_hour).zfill(2),
        "%minute%": str(now.tm_min).zfill(2),
        "%second%": str(now.tm_sec).zfill(2),
    }
    for token, value in values.items():
        prefix = prefix.replace(token, value)
    return prefix


def _save_is_enabled(switch: bool, save_when: str) -> bool:
    mode = str(save_when or "FALSE").strip().upper()
    if mode == "BOTH":
        return True
    if mode == "NONE":
        return False
    if mode == "TRUE":
        return bool(switch)
    if mode == "FALSE":
        return not bool(switch)
    raise ValueError(f"Unsupported save_when value: {save_when!r}.")


class JLCConditionalSaveImage:
    """Save from one selected branch, with saving optionally disabled per state."""

    CATEGORY = "JLC Flux2 ControlNet/Utilities"
    SEARCH_ALIASES = [
        "conditional save",
        "lazy image save",
        "conditional PNG save",
    ]
    DESCRIPTION = (
        "Requests only the selected lazy image branch and saves lossless PNGs for "
        "configured Boolean states to the configured output or an explicitly selected local folder."
    )
    FUNCTION = "save_images"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("selected_image", "image_save_path")
    OUTPUT_TOOLTIPS = (
        "Selected image passed through.",
        "Path of the saved image, when saving succeeds.",
    )
    OUTPUT_NODE = True

    def __init__(self) -> None:
        self.type = "output"
        self.prefix_append = ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_on_true": (
                    "IMAGE",
                    {
                        "lazy": True,
                        "tooltip": (
                            "Lazy IMAGE used when switch is TRUE. In Flux2 cache workflows, "
                            "this is commonly the final inference image branch."
                        ),
                    },
                ),
                "image_on_false": (
                    "IMAGE",
                    {
                        "lazy": True,
                        "tooltip": (
                            "Lazy IMAGE used when switch is FALSE. In Flux2 cache workflows, "
                            "this is commonly the cache-prep or proof branch."
                        ),
                    },
                ),
                "switch": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Shared branch selector. Connect cache_set from Conditioning Cache Prep: "
                            "TRUE selects normal inference; FALSE selects the cache-prep or proof branch."
                        ),
                    },
                ),
                "save_when": (
                    _SAVE_WHEN_VALUES,
                    {
                        "default": "TRUE",
                        "tooltip": (
                            "Which switch states write a PNG. TRUE (default) saves the inference "
                            "image when cache_set is TRUE. The selected branch is still executed "
                            "when saving is disabled."
                        ),
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "ComfyUI",
                        "tooltip": (
                            "Filename prefix. Standard ComfyUI formatting tokens and "
                            "%batch_num% are supported."
                        ),
                    },
                ),
                "output_folder": (
                    "STRING",
                    {
                        "default": "output",
                        "tooltip": (
                            "Use 'output', a relative subfolder inside the ComfyUI output "
                            "directory, or an explicit absolute destination on a local drive. "
                            "Only run trusted workflows; the selected folder bounds filename paths."
                        ),
                    },
                ),
                "compress_level": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 9,
                        "step": 1,
                        "tooltip": (
                            "PNG lossless compression: 0 = none/fastest/largest, "
                            "9 = strongest/slower/smallest. Does not affect metadata."
                        ),
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    def check_lazy_status(
        self,
        image_on_true: torch.Tensor | None = None,
        image_on_false: torch.Tensor | None = None,
        switch: bool = False,
        **kwargs: Any,
    ) -> list[str]:
        """Request only the currently selected expensive image dependency."""

        if bool(switch):
            return ["image_on_true"] if image_on_true is None else []
        return ["image_on_false"] if image_on_false is None else []

    def save_images(
        self,
        image_on_true: torch.Tensor | None,
        image_on_false: torch.Tensor | None,
        switch: bool,
        save_when: str,
        filename_prefix: str,
        output_folder: str,
        compress_level: int = 4,
        prompt: Any = None,
        extra_pnginfo: dict[str, Any] | None = None,
    ) -> tuple[str]:
        images = image_on_true if bool(switch) else image_on_false

        if images is None:
            selected_name = "image_on_true" if bool(switch) else "image_on_false"
            raise ValueError(
                "JLC Conditional Save Image selected "
                f"{selected_name}, but that lazy IMAGE input was not supplied."
            )
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError(
                "JLC Conditional Save Image expected a rank-4 ComfyUI IMAGE tensor."
            )
        if images.shape[0] < 1:
            raise ValueError("JLC Conditional Save Image received an empty image batch.")

        if not _save_is_enabled(bool(switch), save_when):
            return (images, "")

        output_root, target_dir = _resolve_output_directory(
            output_folder, folder_paths.get_output_directory()
        )
        filename_prefix = str(filename_prefix or "ComfyUI") + self.prefix_append
        height = int(images[0].shape[0])
        width = int(images[0].shape[1])
        filename_prefix = _ordinary_path(_format_filename_prefix(filename_prefix, width, height))
        _validate_path_form(filename_prefix)
        subfolder, filename = os.path.split(os.path.normpath(filename_prefix))
        _validate_path_components(subfolder)
        save_dir = _inside_output(target_dir, os.path.join(target_dir, subfolder))
        _inside_output(output_root, save_dir)
        # Check the generated filename before the native helper can create a folder.
        _validate_path_components(filename.replace("%batch_num%", "0") + "_00001.png")

        # The prefix directory is already resolved and authorized. The native
        # helper receives only the basename and retains its filename-counter logic.
        full_output_folder, filename, counter, _subfolder, _ = (
            folder_paths.get_save_image_path(
                filename,
                save_dir,
                width,
                height,
            )
        )
        full_output_folder = _inside_output(output_root, full_output_folder)

        last_saved_path = ""
        compression = max(0, min(9, int(compress_level)))

        for batch_number, image in enumerate(images):
            array = image.detach().to(device="cpu").float().numpy()
            array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
            pil_image = Image.fromarray(array)

            metadata = None
            if not args.disable_metadata:
                metadata = PngInfo()
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                if extra_pnginfo is not None:
                    for key, value in extra_pnginfo.items():
                        metadata.add_text(str(key), json.dumps(value))

            filename_with_batch = filename.replace("%batch_num%", str(batch_number))
            while True:
                png_name = f"{filename_with_batch}_{counter:05}.png"
                _validate_path_components(png_name)
                if os.path.basename(png_name) != png_name:
                    raise ValueError("The generated PNG filename must be a single filename.")
                png_path = os.path.join(full_output_folder, png_name)
                _inside_output(output_root, png_path)
                try:
                    # Exclusive creation also refuses existing file links and
                    # competing saves that claimed the same counter.
                    stream = open(png_path, "xb")
                except FileExistsError:
                    counter += 1
                    continue
                break
            with stream:
                pil_image.save(
                    stream,
                    format="PNG",
                    pnginfo=metadata,
                    compress_level=compression,
                )
            last_saved_path = png_path
            counter += 1

        return (images, last_saved_path)
