# Conditional Save Image

## JLC Conditional Save Image

Serialized identifier: `JLCConditionalSaveImage`

**Status:** Stable utility

This output node combines lazy branch selection with optional PNG saving for mutually exclusive workflow paths. It can route an optional [explicit conditioning cache preparation](cache-preparation.md) branch and normal inference or other image-producing branches. Ordinary qualifying automatic conditioning preparation works with the usual native sampler and does not require this utility.

## Inputs

| Input | Type | Default | Purpose |
|---|---|---:|---|
| `image_on_true` | IMAGE, lazy | — | Requested only when `switch` is true. |
| `image_on_false` | IMAGE, lazy | — | Requested only when `switch` is false. |
| `switch` | BOOLEAN | `false` | Selects the active expensive branch. |
| `save_when` | dropdown | `TRUE` | Chooses which switch states write PNG files. |
| `filename_prefix` | STRING | `ComfyUI` | Supports normal ComfyUI formatting and `%batch_num%`. |
| `output_folder` | STRING | `output` | Configured ComfyUI output root, relative subfolder, or explicitly selected absolute local directory. |
| `compress_level` | INT | `4` | PNG compression `0–9`. |

Hidden prompt and workflow metadata are embedded unless ComfyUI metadata writing is disabled.

## `save_when` values

| Value | Save behavior |
|---|---|
| `FALSE` | Save only when the switch is false. |
| `TRUE` | Save only when the switch is true (default). |
| `BOTH` | Save in either state. |
| `NONE` | Execute and return the selected image without saving. |

## Outputs

- `selected_image` (IMAGE): the selected image tensor, passed through.
- `image_save_path` (STRING): the final successfully saved PNG path for the selected batch.

When saving is disabled for the selected state, the image path is an empty string.

## Lazy execution

Only the selected image input is requested. This is the important difference from a node that merely chooses between two already evaluated images.

An optional explicit setup/inference workflow can connect the Conditioning Cache Prep `cache_set` output to `switch` and use:

- false branch = cache preparation or proof image;
- true branch = final inference;
- `save_when = TRUE` (default).

The setup branch executes without writing a final image, and the inference branch is saved. The default filename prefix produces names such as `ComfyUI_00001.png`, with an underscore before the five-digit counter.

## Output paths

- `output` writes to the ComfyUI output directory.
- A relative folder resolves inside the output directory.
- An explicit absolute local destination may select a directory outside ComfyUI's configured output, including another local drive. Its resolved directory becomes the save boundary.
- Relative paths and absolute paths spelled under the configured output root must resolve within that root, including when symbolic links or Windows junctions are present. Environment-variable and user-directory expansion follows the same rules. Absolute destinations containing parent traversal are rejected.
- The node validates the filename prefix, its resolved subdirectory and each final PNG path. Exclusive file creation preserves occupied files and file links. The node advances the image counter on an occupied filename, subject to path containment validation.

Conditional Save Image uses strengthened filesystem path validation to guard against unintended directory escapes through symbolic links and junctions, while retaining support for explicitly selected absolute local output directories. Filename paths must remain within the selected destination. Run trusted workflows because an absolute local destination can select a folder accessible to the ComfyUI process.

When saving is disabled for the selected state, the node returns the selected image and an empty path without resolving the output location or creating files or directories.

Allowed filesystem aliases return canonical directory paths. Ordinary extended DOS local path spelling is supported, while ambiguous Windows drive-relative/current-drive-rooted paths, reserved/stream/device forms and unrelated UNC shares are rejected. Batch counter selection can advance differently to preserve previously saved files.

The path checks resolve existing links and validate before directory creation and file writing. They assume trusted control of the configured or explicitly selected output directory and its ancestor/descendant hierarchy. A concurrent local actor able to rename a parent, substitute a symlink or change a reparse point between validation and filesystem use can defeat path-based containment. Exclusive creation protects occupied final filenames at open time. The implementation provides no atomic parent-directory containment or general filesystem sandbox, and a write or encoding failure can leave an incomplete newly allocated PNG. Real Windows junctions and hardlinks were exercised, with controlled mocks for symbolic-link cases where privileges prevented creation. Physical UNC/network-share cases, POSIX/macOS link behavior and hostile concurrent directory substitution were not qualified in this correction.

Inspect example workflow output paths before running on another machine.


---

[Documentation home](../README.md) · [Project README](../../README.md)
