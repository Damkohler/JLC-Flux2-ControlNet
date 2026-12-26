/*
 * Shared dynamic layout for both ControlNet Orchestrators, Reference Orchestrator and deprecated Hint/Reference prep nodes; includes native tooltip and cache-control visibility integration for applicable nodes. Complete modern input/output snapshots restore before native configuration; legacy and incomplete layouts retain reconciliation and widget migration. Adapter socket topology remains fixed.
 * Project: JLC Flux2 ControlNet (https://github.com/Damkohler/JLC-Flux2-ControlNet).
 * Concept and implementation by J. L. Córdova, with development assistance from
 * ChatGPT (OpenAI) and Claude Code (Anthropic). ComfyUI interoperability: https://github.com/comfyanonymous/ComfyUI.
 * Copyright (c) 2026 J. L. Córdova. MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * JLC Flux2 Dynamic Slot Visibility Helpers
 * -----------------------------------------
 * Shared frontend companion for FLUX.2 cache-prep and orchestrator nodes.
 * Python predeclares each node's fixed maximum image slots, while this helper
 * exposes only slot_count sockets and hides per-slot widgets above slot_count.
 * Backend nodes must still treat slot_count as authoritative.
 */

const { app } = window.comfyAPI.app;

const SLOT_COUNT_WIDGET = "slot_count";
const LEGACY_UPDATE_BUTTON_LABEL = "Update Visible Slots";
const UPDATE_BUTTON_LABEL = "Update Active Slots";

const NODE_CONFIG = {
    JLCFlux2HintLatentCachePrep: {
        maxSlots: 4,
        inputPrefix: "control_image_",
        inputStartIndex: 1,
        slotWidgets: () => [],
        layoutKey: "__jlc_flux2_hint_cache_prep_layout",
        installFlag: "__jlc_flux2_hint_cache_prep_installed",
    },
    JLCFlux2ReferenceLatentCachePrep: {
        maxSlots: 10,
        inputPrefix: "reference_image_",
        inputStartIndex: 1,
        slotWidgets: () => [],
        layoutKey: "__jlc_flux2_reference_cache_prep_layout",
        installFlag: "__jlc_flux2_reference_cache_prep_installed",
    },
    JLCFlux2ReferenceImageOrchestrator: {
        maxSlots: 10,
        inputPrefix: "reference_image_",
        inputStartIndex: 1,
        outputPrefix: "reference_image_",
        outputStartIndex: 1,
        outputTrailingNames: ["diagnostics_json"],
        slotWidgets: (index) => [`enabled_${index}`],
        layoutKey: "__jlc_flux2_reference_orchestrator_layout",
        installFlag: "__jlc_flux2_reference_orchestrator_installed",
    },
    JLCFlux2ControlNetOrchestrator: {
        maxSlots: 4,
        inputPrefix: "control_image_",
        inputStartIndex: 1,
        outputPrefix: "control_image_",
        outputStartIndex: 1,
        outputTrailingNames: [],
        slotWidgets: (index) => [
            `strength_${index}`,
            `start_percent_${index}`,
            `end_percent_${index}`,
        ],
        layoutKey: "__jlc_flux2_controlnet_orchestrator_layout",
        installFlag: "__jlc_flux2_controlnet_orchestrator_installed",
    },
    JLCFlux2ControlNetOrchestratorAdvanced: {
        maxSlots: 4,
        inputPrefix: "control_image_",
        inputStartIndex: 1,
        outputPrefix: "control_image_",
        outputStartIndex: 1,
        outputTrailingNames: [],
        slotWidgets: (index) => [
            `strength_${index}`,
            `start_percent_${index}`,
            `end_percent_${index}`,
        ],
        layoutKey: "__jlc_flux2_controlnet_orchestrator_advanced_layout",
        installFlag: "__jlc_flux2_controlnet_orchestrator_advanced_installed",
    },
};


const CACHE_HEADING = "__jlc_advanced_cache_controls";
const CACHE_LAYOUT_REVISION = "jlc_cache_controls_layout";
const CACHE_FIELDS = [
    "override_cache_settings", "cache_enabled", "cache_max_entries",
    "cache_max_cpu_mb", "clear_cache_before_run",
];
const CACHE_DEFAULTS = {
    override_cache_settings: false,
    cache_enabled: true,
    cache_max_entries: 32,
    cache_max_cpu_mb: 256,
    clear_cache_before_run: false,
};
const slotFields = (index) => [
    `strength_${index}`, `start_percent_${index}`, `end_percent_${index}`,
];
const LEGACY_ORCHESTRATOR = [
    SLOT_COUNT_WIDGET, ...slotFields(1), "diagnostics",
    ...slotFields(2), ...slotFields(3), ...slotFields(4),
];
const HISTORICAL_ORCHESTRATOR = [...slotFields(1), ...slotFields(2), "diagnostics"];
const ORCHESTRATOR_VALUES = [
    SLOT_COUNT_WIDGET, ...slotFields(1), ...slotFields(2), ...slotFields(3),
    ...slotFields(4), ...CACHE_FIELDS, "diagnostics",
];
const ADAPTER_VALUES = [...CACHE_FIELDS, "diagnostics"];
const REFERENCE_ROUTINE = [
    "apply_to", "reference_latents_method", SLOT_COUNT_WIDGET,
    ...Array.from({ length: 10 }, (_, index) => `enabled_${index + 1}`),
];
const LEGACY_REFERENCE = [...REFERENCE_ROUTINE, ...CACHE_FIELDS.slice(1), "diagnostics"];
const REFERENCE_VALUES = [...REFERENCE_ROUTINE, ...CACHE_FIELDS, "diagnostics"];
const CACHE_LAYOUTS = {
    JLCFlux2ControlNetOrchestrator: {
        legacy: LEGACY_ORCHESTRATOR, historical: HISTORICAL_ORCHESTRATOR,
        values: ORCHESTRATOR_VALUES, slots: true,
    },
    JLCFlux2ControlNetOrchestratorAdvanced: {
        legacy: LEGACY_ORCHESTRATOR, values: ORCHESTRATOR_VALUES, slots: true,
    },
    JLCFlux2ControlNetInpaintAdapter: { legacy: ["diagnostics"], values: ADAPTER_VALUES },
    JLCFlux2ControlNetInpaintAdapterAdvanced: { legacy: ["diagnostics"], values: ADAPTER_VALUES },
    JLCFlux2ReferenceImageOrchestrator: { legacy: LEGACY_REFERENCE, values: REFERENCE_VALUES, slots: true, reference: true },
};

function nonSerialized(widget) {
    // The workflow serializer and API prompt exporter check different flags.
    widget.serialize = false;
    widget.options ??= {};
    widget.options.serialize = false;
    return widget;
}

function addCacheHeading(node) {
    const existing = node.widgets?.find((widget) => widget.name === CACHE_HEADING);
    if (existing) return existing;

    if (typeof node.addDOMWidget === "function") {
        const element = document.createElement("div");
        element.textContent = "Advanced Cache Controls";
        element.style.cssText = [
            "font-size:11px", "font-weight:600", "line-height:16px",
            "color:var(--input-text, #aaa)", "border-bottom:1px solid currentColor",
            "opacity:.8", "pointer-events:none", "overflow:hidden", "white-space:nowrap",
        ].join(";");
        return nonSerialized(node.addDOMWidget(CACHE_HEADING, "jlc-cache-heading", element, {
            serialize: false,
            margin: 2,
            hideOnZoom: false,
            getMinHeight: () => 22,
            getMaxHeight: () => 22,
            surfaces: { canvas: "shown", vueNode: "shown", panel: "never" },
            hideInPanel: true,
        }));
    }

    // Older canvas renderers can draw a static widget without a DOM overlay.
    const heading = {
        name: CACHE_HEADING, type: "jlc-cache-heading", value: null, serialize: false,
        options: { serialize: false, canvasOnly: true, hideInPanel: true },
        computeSize: () => [60, 22],
        draw(ctx, _node, width, y) {
            ctx.save();
            ctx.fillStyle = "#aaa";
            ctx.font = "bold 11px sans-serif";
            ctx.fillText("Advanced Cache Controls", 10, y + 12);
            ctx.fillRect(10, y + 17, Math.max(0, width - 20), 1);
            ctx.restore();
        },
        mouse: () => false,
    };
    if (typeof node.addCustomWidget === "function") {
        return nonSerialized(node.addCustomWidget(heading) || heading);
    }
    return null;
}

function arrangeCacheWidgets(node, layout) {
    const heading = addCacheHeading(node);
    if (!node.widgets) return;
    const names = [...layout.values];
    if (heading) names.splice(names.indexOf("override_cache_settings"), 0, CACHE_HEADING);
    if (layout.slots) names.push(UPDATE_BUTTON_LABEL);
    const widgets = node.widgets;
    const ordered = names.map((name) => widgets.find((widget) => widget.name === name)).filter(Boolean);
    // Retain any other extension widgets without moving input or output slots.
    ordered.push(...widgets.filter((widget) => !ordered.includes(widget)));
    if (ordered.some((widget, i) => widgets[i] !== widget)) node.widgets = ordered;
}

function widgetDefaults(layout) {
    const defaults = { ...CACHE_DEFAULTS, diagnostics: true };
    if (layout.reference) {
        defaults.apply_to = "positive_and_negative";
        defaults.reference_latents_method = "do_not_set";
        defaults.slot_count = 2;
        for (let i = 1; i <= 10; i++) defaults[`enabled_${i}`] = true;
    } else if (layout.slots) {
        defaults.slot_count = 2;
        for (let i = 1; i <= 4; i++) {
            defaults[`strength_${i}`] = 0.5;
            defaults[`start_percent_${i}`] = 0;
            defaults[`end_percent_${i}`] = 1;
        }
    }
    return defaults;
}

function normalizeCacheLayout(node, info, layout) {
    const revision = info.properties?.[CACHE_LAYOUT_REVISION];
    const values = info.widgets_values;
    const named = info.widgets_values_named;
    const fail = () => {
        throw new Error(`JLC Flux2: unrecognized or inconsistent cache-control widget layout for ${node.comfyClass || node.type}. Restore a recognized workflow or review its saved widget values.`);
    };
    if (revision !== undefined && revision !== 1) fail();
    if (values != null && !Array.isArray(values)) fail();
    if (named != null && (typeof named !== "object" || Array.isArray(named))) fail();

    let fields;
    let positional = values ?? [];
    if (revision === 1) {
        fields = layout.values;
    } else if (positional.length) {
        if (layout.slots && positional.length === layout.legacy.length + 1) {
            if (positional.at(-1) !== null) fail();
            positional = positional.slice(0, -1);
        }
        if (positional.length === layout.legacy.length) fields = layout.legacy;
        else if (layout.historical && positional.length === layout.historical.length) fields = layout.historical;
        else fail();
    } else if (named && Object.keys(named).length) {
        if (layout.values.every((name) => Object.hasOwn(named, name))) fields = layout.values;
        else if (layout.legacy.every((name) => Object.hasOwn(named, name))) fields = layout.legacy;
        else if (layout.historical?.every((name) => Object.hasOwn(named, name))) fields = layout.historical;
        else fail();
    } else {
        fields = [];
    }

    if (positional.length && positional.length !== fields.length) fail();
    const restored = widgetDefaults(layout);
    if (fields === layout.historical) restored.slot_count = 2;
    if (layout.reference && fields === layout.legacy) restored.override_cache_settings = true;
    for (let i = 0; i < fields.length; i++) {
        const name = fields[i];
        const hasNamed = named != null && Object.hasOwn(named, name);
        if (!positional.length && !hasNamed) fail();
        if (positional.length && hasNamed && named[name] !== positional[i]) fail();
        const value = hasNamed ? named[name] : positional[i];
        if (typeof restored[name] === "boolean" ? typeof value !== "boolean" :
            typeof restored[name] === "string" ? typeof value !== "string" : !Number.isFinite(value)) fail();
        restored[name] = value;
    }
    if (named) {
        for (const name of Object.keys(named)) {
            if (layout.slots && [UPDATE_BUTTON_LABEL, LEGACY_UPDATE_BUTTON_LABEL].includes(name) && named[name] === null) continue;
            if (!fields.includes(name)) fail();
        }
    }
    return {
        ...info,
        properties: { ...info.properties, [CACHE_LAYOUT_REVISION]: 1 },
        widgets_values: layout.values.map((name) => restored[name]),
        widgets_values_named: Object.fromEntries(layout.values.map((name) => [name, restored[name]])),
    };
}

const JLC_PRIMARY_BUTTON_BLUE = "#0B8CE9";
const JLC_PRIMARY_BUTTON_TEXT = "#FFFFFF";

function slotInputName(index, config) {
    return `${config.inputPrefix}${index}`;
}

function slotOutputName(index, config) {
    return `${config.outputPrefix}${index}`;
}

function getSlotCount(node, config) {
    const widget = node.widgets?.find((w) => w.name === SLOT_COUNT_WIDGET);
    const raw = Number.parseInt(widget?.value ?? 1, 10);
    if (!Number.isFinite(raw)) return 1;
    return Math.max(1, Math.min(config.maxSlots, raw));
}

function findInputIndex(node, name) {
    return node.inputs?.findIndex((input) => input.name === name) ?? -1;
}

function hasInput(node, name) {
    return findInputIndex(node, name) >= 0;
}

function removeInputByName(node, name) {
    const index = findInputIndex(node, name);
    if (index < 0) return false;
    node.removeInput(index);
    return true;
}

function ensureInput(node, name, type, options) {
    if (hasInput(node, name)) return;
    node.addInput(name, type, options);
}

function findOutputIndex(node, name) {
    return node.outputs?.findIndex((output) => output.name === name) ?? -1;
}

function hasOutput(node, name) {
    return findOutputIndex(node, name) >= 0;
}

function removeOutputByName(node, name) {
    const index = findOutputIndex(node, name);
    if (index < 0) return false;
    node.removeOutput(index);
    return true;
}

function syncOutputLinkSlots(node) {
    if (!node.outputs || !node.graph?.links) return;
    for (let slot = 0; slot < node.outputs.length; slot++) {
        for (const linkId of node.outputs[slot].links || []) {
            const link = node.graph.links[linkId];
            if (link) link.origin_slot = slot;
        }
    }
}

function firstTrailingOutputIndex(node, config) {
    for (const name of config.outputTrailingNames || []) {
        const index = findOutputIndex(node, name);
        if (index >= 0) return index;
    }
    return -1;
}

function ensureOutput(node, name, type, options, config) {
    if (hasOutput(node, name)) return;
    node.addOutput(name, type, options);

    const addedIndex = findOutputIndex(node, name);
    const beforeIndex = firstTrailingOutputIndex(node, config);
    if (addedIndex < 0 || beforeIndex < 0 || addedIndex < beforeIndex) return;

    const [output] = node.outputs.splice(addedIndex, 1);
    node.outputs.splice(beforeIndex, 0, output);
    syncOutputLinkSlots(node);
}

function rememberWidgetLayout(widget, config) {
    if (!widget[config.layoutKey]) {
        widget[config.layoutKey] = {
            type: widget.type,
            computeSize: widget.computeSize,
            hidden: widget.hidden,
        };
    }
}

function hideWidget(widget, config) {
    rememberWidgetLayout(widget, config);
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.hidden = true;
}

function showWidget(widget, config) {
    const layout = widget[config.layoutKey];
    if (layout) {
        widget.type = layout.type;
        widget.computeSize = layout.computeSize;
        widget.hidden = layout.hidden ?? false;
    } else {
        widget.hidden = false;
    }
}

function rebuildSlotInputs(node, config, count) {
    if (!node.inputs) node.inputs = [];

    for (let i = config.maxSlots; i > count; i--) {
        removeInputByName(node, slotInputName(i, config));
    }

    for (let i = config.inputStartIndex; i <= count; i++) {
        ensureInput(node, slotInputName(i, config), "IMAGE", { shape: 7 });
    }
}

function rebuildSlotOutputs(node, config, count) {
    if (!config.outputPrefix) return;
    if (!node.outputs) node.outputs = [];

    for (let i = config.maxSlots; i > count; i--) {
        removeOutputByName(node, slotOutputName(i, config));
    }

    for (let i = config.outputStartIndex ?? 1; i <= count; i++) {
        ensureOutput(node, slotOutputName(i, config), "IMAGE", { shape: 7 }, config);
    }

    syncOutputLinkSlots(node);
}

function updateSlotWidgets(node, config, count) {
    if (!node.widgets) return;
    for (let i = 1; i <= config.maxSlots; i++) {
        const visible = i <= count;
        for (const name of config.slotWidgets(i) || []) {
            const widget = node.widgets.find((w) => w.name === name);
            if (!widget) continue;
            if (visible) showWidget(widget, config);
            else hideWidget(widget, config);
        }
    }
}

function resizeNodeToVisibleContent(node) {
    if (!node.computeSize || !node.size) return;
    const currentWidth = node.size[0] ?? 240;
    const computed = node.computeSize();
    if (!computed) return;
    const newWidth = Math.max(currentWidth, computed[0]);
    const newHeight = computed[1];
    if (node.setSize) node.setSize([newWidth, newHeight]);
    else {
        node.size[0] = newWidth;
        node.size[1] = newHeight;
        node.onResize?.(node.size);
    }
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

function stylePrimaryButton(widget) {
    widget.draw = function (ctx, node, widgetWidth, y, widgetHeight) {
        const marginX = 10;
        const marginY = 2;
        const x = marginX;
        const h = Math.max(18, widgetHeight - marginY * 2);
        const w = Math.max(40, widgetWidth - marginX * 2);
        const buttonY = y + marginY;
        ctx.save();
        roundedRectPath(ctx, x, buttonY, w, h, 5);
        ctx.fillStyle = JLC_PRIMARY_BUTTON_BLUE;
        ctx.fill();
        ctx.fillStyle = JLC_PRIMARY_BUTTON_TEXT;
        ctx.font = "bold 12px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(widget.name, x + w / 2, buttonY + h / 2);
        ctx.restore();
    };
}

function applyVisibleSlotCount(node, config) {
    const count = getSlotCount(node, config);

    rebuildSlotInputs(node, config, count);
    rebuildSlotOutputs(node, config, count);
    updateSlotWidgets(node, config, count);

    const countWidget = node.widgets?.find((w) => w.name === SLOT_COUNT_WIDGET);
    if (countWidget && countWidget.value !== count) countWidget.value = count;

    resizeNodeToVisibleContent(node);
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
}

function install(node, config, cacheLayout) {
    if (node[config.installFlag]) return;
    node[config.installFlag] = true;

    let configured = false;
    const originalOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        configured = true;
        const result = originalOnConfigure?.apply(this, arguments);
        requestAnimationFrame(() => applyVisibleSlotCount(this, config));
        return result;
    };

    const countWidget = node.widgets?.find((w) => w.name === SLOT_COUNT_WIDGET);
    if (countWidget) {
        const originalCallback = countWidget.callback;
        countWidget.callback = function () {
            const result = originalCallback?.apply(this, arguments);
            if (!arguments[1]) requestAnimationFrame(() => applyVisibleSlotCount(node, config));
            return result;
        };
    }

    const updateButton = node.addWidget("button", cacheLayout?.slots ? UPDATE_BUTTON_LABEL : LEGACY_UPDATE_BUTTON_LABEL, null, () => {
        applyVisibleSlotCount(node, config);
    });
    if (cacheLayout?.slots) {
        updateButton.tooltip = "Apply the selected active slot count to the node's visible sockets and per-slot controls.";
    }
    stylePrimaryButton(updateButton);
    if (cacheLayout?.slots) nonSerialized(updateButton);

    requestAnimationFrame(() => {
        if (!cacheLayout?.slots || !configured) applyVisibleSlotCount(node, config);
    });
}

const CACHE_VISIBILITY = { layoutKey: "__jlc_cache_control_visibility" };

function refreshCacheVisibility(node) {
    const override = node.widgets?.find(w => w.name === "override_cache_settings");
    if (!override) return;
    const linked = name => node.inputs?.some(input => input.name === name && input.link != null);
    const expanded = override.value === true || linked(override.name);
    let changed = false;
    for (const name of CACHE_FIELDS.slice(1, 4)) {
        const widget = node.widgets.find(w => w.name === name);
        if (!widget) continue;
        const visible = expanded || linked(name);
        if (visible === !widget.hidden) continue;
        if (visible) showWidget(widget, CACHE_VISIBILITY);
        else hideWidget(widget, CACHE_VISIBILITY);
        changed = true;
    }
    if (changed) {
        resizeNodeToVisibleContent(node);
        node.setDirtyCanvas?.(true, true);
    }
}

function installCacheVisibility(node) {
    const override = node.widgets?.find(w => w.name === "override_cache_settings");
    if (!override) return;
    const schedule = () => requestAnimationFrame(() => refreshCacheVisibility(node));
    const callback = override.callback;
    override.callback = function (...args) {
        const result = callback?.apply(this, args);
        schedule();
        return result;
    };
    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const result = connections?.apply(this, args);
        schedule();
        return result;
    };
    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        schedule();
        return result;
    };
    schedule();
}

// The native loader merges arrays into the current arrays without truncating
// trailing slots. Complete snapshots can be restored directly; retain legacy
// merging if a saved layout omits fixed sockets from the current definition.
function hasCompleteSlotSnapshot(current, saved, prefix, maxSlots) {
    if (!Array.isArray(saved) || !Array.isArray(current)) return false;
    const names = saved.map(slot => slot?.name);
    const unique = new Set(names);
    if (unique.size !== names.length || names.some(name => typeof name !== "string")) return false;
    const dynamic = new Set(Array.from({ length: maxSlots }, (_, i) => prefix + (i + 1)));
    return current.every(slot => dynamic.has(slot.name) || unique.has(slot.name));
}

app.registerExtension({
    name: "JLC.Flux2.DynamicSlots",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const config = NODE_CONFIG[nodeData?.name];
        const cacheLayout = CACHE_LAYOUTS[nodeData?.name];
        if (!config && !cacheLayout) return;
        const configure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info, ...args) {
            const normalized = cacheLayout ? normalizeCacheLayout(this, info, cacheLayout) : info;
            if (cacheLayout) arrangeCacheWidgets(this, cacheLayout);
            // Historical widget layouts keep their established migration path.
            const exactRestore = config && (!cacheLayout || info?.properties?.[CACHE_LAYOUT_REVISION] === 1);
            if (exactRestore && hasCompleteSlotSnapshot(this.inputs, normalized?.inputs, config.inputPrefix, config.maxSlots)) {
                this.inputs = [];
            }
            if (exactRestore && config.outputPrefix && hasCompleteSlotSnapshot(this.outputs, normalized?.outputs, config.outputPrefix, config.maxSlots)) {
                this.outputs = [];
            }
            return configure.call(this, normalized, ...args);
        };
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            if (config) install(this, config, cacheLayout);
            if (cacheLayout) {
                arrangeCacheWidgets(this, cacheLayout);
                this.properties ??= {};
                this.properties[CACHE_LAYOUT_REVISION] = 1;
                installCacheVisibility(this);
                resizeNodeToVisibleContent(this);
            }
            return result;
        };
    },
});
