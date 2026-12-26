/*
 * Unified layout owns reference, hint and inpaint sockets and the hidden wire contract. Preserves saved input arrays during native configuration and protects wired sockets from destructive layout removal.
 * Project: JLC Flux2 ControlNet (https://github.com/Damkohler/JLC-Flux2-ControlNet).
 * Concept and implementation by J. L. Córdova, with development assistance from
 * ChatGPT (OpenAI) and Claude Code (Anthropic). ComfyUI interoperability: https://github.com/comfyanonymous/ComfyUI.
 * Copyright (c) 2026 J. L. Córdova. MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * JLC Flux2 Conditioning Cache Prep - Dynamic Input Layout
 * ---------------------------------------------------------
 * Dedicated frontend for the additive unified cache-preparation node.
 * It does not modify the released shared dynamic-slot frontend.
 */

const { app } = window.comfyAPI.app;

const NODE_NAME = "JLCFlux2ConditioningCachePrep";
const REFERENCE_WIDGET = "reference_count";
const CONTROL_WIDGET = "control_count";
const INPAINT_WIDGET = "use_inpaint";
const APPLY_BUTTON_LABEL = "Apply Input Layout";
const MAX_REFERENCES = 10;
const MAX_CONTROLS = 4;
const INSTALL_FLAG = "__jlc_flux2_conditioning_cache_layout_installed";
const EMPTY_LATENT_NAME = "empty_flux2_latent";
const CONTRACT_WIDGET = "input_connection_contract";
const CONTRACT_REVISION = "jlc-flux2-conditioning-cache-input-wires-v1";

const BUTTON_BLUE = "#0B8CE9";
const BUTTON_TEXT = "#FFFFFF";

function widget(node, name) {
    return node.widgets?.find((candidate) => candidate.name === name);
}

function boundedInt(value, minimum, maximum) {
    const parsed = Number.parseInt(value, 10);
    if (!Number.isFinite(parsed)) return minimum;
    return Math.max(minimum, Math.min(maximum, parsed));
}

function desiredLayout(node) {
    const referenceCount = boundedInt(widget(node, REFERENCE_WIDGET)?.value, 0, MAX_REFERENCES);
    const controlCount = boundedInt(widget(node, CONTROL_WIDGET)?.value, 0, MAX_CONTROLS);
    const rawInpaint = widget(node, INPAINT_WIDGET)?.value;
    const useInpaint = rawInpaint === true || rawInpaint === 1 || rawInpaint === "true";

    const names = [];
    if (controlCount > 0 || useInpaint) names.push(EMPTY_LATENT_NAME);
    for (let index = 1; index <= referenceCount; index++) {
        names.push(`reference_image_${index}`);
    }
    for (let index = 1; index <= controlCount; index++) {
        names.push(`control_image_${index}`);
    }
    if (useInpaint) names.push("inpaint_image", "inpaint_mask");

    return { referenceCount, controlCount, useInpaint, names };
}

function isManagedInput(name) {
    return (
        name === EMPTY_LATENT_NAME ||
        // Legacy v0.1.1 sockets are managed so an unconnected old node can cleanly migrate.
        name === "target_latent" ||
        name === "passthrough_image" ||
        /^reference_image_\d+$/.test(name) ||
        /^control_image_\d+$/.test(name) ||
        name === "inpaint_image" ||
        name === "inpaint_mask"
    );
}

function inputType(name) {
    if (name === EMPTY_LATENT_NAME) return "LATENT";
    if (name === "inpaint_mask") return "MASK";
    return "IMAGE";
}

function inputOptions(name) {
    if (name === EMPTY_LATENT_NAME) {
        return {
            tooltip:
                "Connect the same Empty Flux2 Latent used by the sampler. " +
                "Do not connect the sampler output or any sampled latent.",
        };
    }
    if (inputType(name) === "IMAGE") return { shape: 7 };
    return undefined;
}

function connected(input) {
    return input?.link !== null && input?.link !== undefined;
}


function buildConnectionContract(node) {
    const layout = desiredLayout(node);
    const wired = {};

    // Record every managed socket that physically exists, including any stale
    // connected socket the layout button has refused to remove. This lets Python
    // distinguish muted/pruned paths from genuinely missing or stale wiring.
    for (const input of node.inputs || []) {
        if (!isManagedInput(input.name)) continue;
        wired[input.name] = connected(input);
    }

    // Explicit false entries make selected-but-missing sockets unambiguous.
    for (const name of layout.names) {
        if (!(name in wired)) wired[name] = false;
    }

    return JSON.stringify({
        revision: CONTRACT_REVISION,
        layout: {
            reference_count: layout.referenceCount,
            control_count: layout.controlCount,
            use_inpaint: layout.useInpaint,
        },
        wired,
    });
}

function updateConnectionContract(node) {
    const contractWidget = widget(node, CONTRACT_WIDGET);
    if (!contractWidget) return "{}";
    const value = buildConnectionContract(node);
    contractWidget.value = value;
    return value;
}

function hideConnectionContractWidget(node) {
    const contractWidget = widget(node, CONTRACT_WIDGET);
    if (!contractWidget) return;

    contractWidget.type = "hidden";
    contractWidget.computeSize = () => [0, -4];
    contractWidget.hidden = true;

    // Prompt serialization calls serializeValue when available. Compute the
    // contract at that moment so the queued prompt always receives current wire
    // state even if the last graph edit happened immediately before queueing.
    contractWidget.serializeValue = () => updateConnectionContract(node);
}

function notifyBlocked(names) {
    const message =
        "JLC Flux2 Conditioning Cache Prep cannot remove connected inputs:\n\n" +
        names.join("\n") +
        "\n\nDisconnect them, then press Apply Input Layout again.";
    window.alert(message);
}

// Modern LiteGraph stores links by target index, not on the socket object.
// Plan moves into vacant target indices before changing the input array.
function orderManagedInputs(node, names) {
    const inputs = node.inputs;
    const rank = new Map(names.map((name, index) => [name, index]));
    const managed = inputs.filter((input) => rank.has(input.name))
        .sort((a, b) => rank.get(a.name) - rank.get(b.name));
    let next = 0;
    const ordered = inputs.map((input) => rank.has(input.name) ? managed[next++] : input);
    if (ordered.every((input, index) => input === inputs[index])) return true;

    const graph = node.graph;
    const occupied = new Map();
    const pending = [];
    // Capture every connection before moving either the sockets or endpoints.
    for (const [slot, input] of inputs.entries()) {
        const id = input.link;
        if (id === null || id === undefined) continue;
        const link = graph?.getLink?.(id) ?? graph?.links?.get?.(id) ?? graph?.links?.[id];
        if (!link || link.target_slot !== slot) return false;
        occupied.set(slot, link);
        const target = ordered.indexOf(input);
        if (slot !== target) pending.push({ link, from: slot, to: target });
    }

    // Inserting a new socket always introduces a vacancy. Plan shifts from
    // that vacancy, so no native endpoint update ever targets an occupied slot.
    const moves = [];
    while (pending.length) {
        const index = pending.findIndex(({ to }) => !occupied.has(to));
        if (index >= 0) {
            const [move] = pending.splice(index, 1);
            moves.push(move);
            occupied.delete(move.from);
            occupied.set(move.to, move.link);
            continue;
        }
        // A previously misordered, wired layout can contain a permutation
        // cycle. Break it only through a real vacant socket, never a fake slot.
        const spare = inputs.findIndex((_, slot) => !occupied.has(slot));
        if (spare < 0) return false;
        const move = pending[0];
        moves.push({ link: move.link, from: move.from, to: spare });
        occupied.delete(move.from);
        occupied.set(spare, move.link);
        move.from = spare;
    }

    const applied = [];
    for (const move of moves) {
        move.link.target_slot = move.to;
        if (move.link.target_slot !== move.to) {
            for (const previous of applied.reverse()) {
                previous.link.target_slot = previous.from;
            }
            return false;
        }
        applied.push(move);
    }

    // Floating reroute links are not part of the connected-input index.
    for (const link of graph?.floatingLinks?.values?.() ?? []) {
        if (link.target_id === node.id && inputs[link.target_slot]) {
            link.target_slot = ordered.indexOf(inputs[link.target_slot]);
        }
    }
    inputs.splice(0, inputs.length, ...ordered);
    return true;
}

function reconcileInputs(node) {
    if (!node.inputs) node.inputs = [];
    const layout = desiredLayout(node);
    const desired = new Set(layout.names);

    const blocked = node.inputs
        .filter((input) => isManagedInput(input.name) && !desired.has(input.name) && connected(input))
        .map((input) => input.name);
    if (blocked.length > 0) {
        notifyBlocked(blocked);
        return false;
    }

    // Remove unused managed sockets from bottom to top.
    for (let index = node.inputs.length - 1; index >= 0; index--) {
        const input = node.inputs[index];
        if (isManagedInput(input.name) && !desired.has(input.name)) {
            node.removeInput(index);
        }
    }

    // Add any newly requested sockets.
    for (const name of layout.names) {
        if (!node.inputs.some((input) => input.name === name)) {
            node.addInput(name, inputType(name), inputOptions(name));
        }
    }

    if (!orderManagedInputs(node, layout.names)) {
        console.warn("JLC Flux2 Conditioning Cache Prep: preserving input order because links could not be moved safely.");
    }

    const refWidget = widget(node, REFERENCE_WIDGET);
    const controlWidget = widget(node, CONTROL_WIDGET);
    const inpaintWidget = widget(node, INPAINT_WIDGET);
    if (refWidget) refWidget.value = layout.referenceCount;
    if (controlWidget) controlWidget.value = layout.controlCount;
    if (inpaintWidget) inpaintWidget.value = layout.useInpaint;

    if (node.computeSize) {
        const currentWidth = node.size?.[0] ?? 260;
        const computed = node.computeSize();
        if (computed) node.setSize?.([Math.max(currentWidth, computed[0]), computed[1]]);
    }
    updateConnectionContract(node);
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
    return true;
}

function roundedRectPath(ctx, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + width - r, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + r);
    ctx.lineTo(x + width, y + height - r);
    ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
    ctx.lineTo(x + r, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
}

function styleButton(button) {
    button.draw = function (ctx, node, width, y, height) {
        const marginX = 10;
        const marginY = 2;
        const x = marginX;
        const h = Math.max(18, height - marginY * 2);
        const w = Math.max(40, width - marginX * 2);
        const buttonY = y + marginY;
        ctx.save();
        roundedRectPath(ctx, x, buttonY, w, h, 5);
        ctx.fillStyle = BUTTON_BLUE;
        ctx.fill();
        ctx.fillStyle = BUTTON_TEXT;
        ctx.font = "bold 12px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(button.name, x + w / 2, buttonY + h / 2);
        ctx.restore();
    };
}

function install(node) {
    if (node[INSTALL_FLAG]) return;
    node[INSTALL_FLAG] = true;

    hideConnectionContractWidget(node);

    let configured = false;
    const originalOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        configured = true;
        const result = originalOnConfigure?.apply(this, arguments);
        requestAnimationFrame(() => {
            hideConnectionContractWidget(this);
            updateConnectionContract(this);
        });
        return result;
    };

    const originalOnConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const result = originalOnConnectionsChange?.apply(this, arguments);
        requestAnimationFrame(() => updateConnectionContract(this));
        return result;
    };

    const originalOnSerialize = node.onSerialize;
    node.onSerialize = function () {
        updateConnectionContract(this);
        return originalOnSerialize?.apply(this, arguments);
    };

    const button = node.addWidget("button", APPLY_BUTTON_LABEL, null, () => {
        reconcileInputs(node);
        updateConnectionContract(node);
    });
    styleButton(button);

    requestAnimationFrame(() => {
        hideConnectionContractWidget(node);
        // Loading/pasting restores sockets and links through ComfyUI. Do not
        // let the pending creation callback change that restored layout.
        if (!configured) reconcileInputs(node);
        updateConnectionContract(node);
    });
}

app.registerExtension({
    name: "JLC.Flux2.ConditioningCachePrep",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME) return;
        const configure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info, ...args) {
            // Native configure merges arrays in place, retaining unused default
            // sockets after undo/reopen. Let the saved input array define the
            // exact topology before native restoration resolves link indexes.
            if (Array.isArray(info?.inputs)) this.inputs = [];
            return configure.call(this, info, ...args);
        };
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            install(this);
            return result;
        };
    },
});
