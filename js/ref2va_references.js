import { app } from "../../scripts/app.js";

const BATCH_REFERENCES = new Set(["MieTelaIdeogramImage", "MieTelaViggleRemake",
    "MieTelaIdeogramImageV2", "MieTelaViggleRemakeV2", "MieTelaCreateRefMod", "MieTelaMagi2Video"]);
const REF2VA_NODES = new Set(["MieTelaRef2VASampler", "MieTelaRef2VAReferences", "MieTelaRef2VAReferencesV2"]);
const REFERENCE_NODES = new Set([...REF2VA_NODES, "MieTelaImage",
    "MieTelaImageV2", ...BATCH_REFERENCES]);
const VIDEO_SOCKET = /^additional_reference_videos[.]video_(\d+)$/;
const PICTURE_SOCKET = /^reference_images[.]ref_image_(\d+)$/;
const AUDIO_SOCKET = /^additional_reference_audio[.]audio_(\d+)$/;
// Per-picture and per-video controls of Tela Ref2VA References V2, one slot per socket. first is the slot of the group's
// first socket: Reference Video, outside the group, is video slot 0.
const PICTURE_SLOTS = { group: "reference_images", first: 0, widget: /^(size_mode|megapixels|prompt_only)_(\d+)$/,
    defaults: { size_mode: "auto", megapixels: 1, prompt_only: false } };
const VIDEO_SLOTS = { group: "additional_reference_videos", first: 1, widget: /^(video_megapixels|video_prompt_only)_(\d+)$/,
    defaults: { video_megapixels: 0, video_prompt_only: false } };

const SOCKET_GROUPS = ["reference_images", "additional_reference_audio", "additional_reference_videos"];

// When a picture or video is disconnected, ComfyUI moves the later ones up a socket. Their links keep their ids, so the
// settings follow. A wire dragged to another socket gets a new link id: it is the vanished link with the same source.
// A slot that a moved one leaves free returns to the defaults. Without the last one nothing moves, so its slot
// keeps the settings for the next one. connected maps the link ids to the slot numbers.
function followSlots(node, slots, connected) {
    const { before, sources } = node.mieTelaSlots?.get(slots) ?? {};
    const current = new Map((node.inputs ?? []).map((input, i) => [input.link, input.link != null && node.getInputLink?.(i)])
        .filter(([, link]) => link).map(([id, link]) => [id, `${link.origin_id}:${link.origin_slot}`]));
    (node.mieTelaSlots ??= new Map()).set(slots, { before: new Map(connected), sources: current });
    if (!before) return;
    const vanished = [...before.keys()].filter(link => !connected.has(link));
    for (const link of connected.keys()) {
        const source = !before.has(link) && current.get(link);
        const i = source ? vanished.findIndex(old => sources.get(old) === source) : -1;
        if (i >= 0) before.set(link, before.get(vanished.splice(i, 1)[0]));
    }
    if (![...connected].some(([link, index]) => before.has(link) && before.get(link) !== index)) return;
    const values = Object.fromEntries(node.widgets.map(w => [w.name, w.value]));
    const previous = new Map([...connected].map(([link, index]) => [index, before.get(link)]));
    for (const widget of node.widgets) {
        const slot = slots.widget.exec(widget.name);
        if (slot) widget.value = values[`${slot[1]}_${previous.get(Number(slot[2]))}`] ?? slots.defaults[slot[1]];
    }
}

// Show slot N while its socket is connected, and a picture's Megapixels only for custom. Widgets are never removed,
// so saved widgets_values keep their positions. When a subgraph takes the whole group of sockets, all its slots show.
function presentSlots(node, slots, connected) {
    if (node.type !== "MieTelaRef2VAReferencesV2" || !Array.isArray(node.widgets)) return;
    followSlots(node, slots, connected);
    const shown = [...connected.values()];
    const group = node.inputs?.some(input => input.name === slots.group && input.link != null);
    const modes = {};
    for (const widget of node.widgets) {
        const slot = slots.widget.exec(widget.name);
        if (slot?.[1] !== "size_mode") continue;
        modes[slot[2]] = widget.value;
        if (!widget.mieTelaSlot) {
            widget.mieTelaSlot = true;
            const previous = widget.callback;
            widget.callback = function (...args) {
                const result = previous?.apply(this, args);
                presentReferences(node);
                return result;
            };
        }
    }
    let changed = false;
    for (const widget of node.widgets) {
        const slot = slots.widget.exec(widget.name);
        if (!slot) continue;
        const index = Number(slot[2]);
        const number = group && index >= slots.first ? shown.length + index - slots.first + 1 : shown.indexOf(index) + 1;
        // Named like its socket, which counts the connected ones only.
        if (number) widget.label = widget.label?.replace(/^(Picture|Video) \d+/, `$1 ${number}`);
        const hidden = !number || (slot[1] === "megapixels" && modes[slot[2]] !== "custom");
        if (widget.hidden !== hidden) changed = true;
        widget.hidden = hidden;
    }
    if (changed && node.computeSize && node.setSize) node.setSize([node.size[0], node.computeSize()[1]]);
}

function presentReferences(node) {
    const pictureSlots = [];
    const audioSlots = [];
    const videoSlots = [];
    for (const input of node.inputs ?? []) {
        if (SOCKET_GROUPS.includes(input.name) && input.type === "COMFY_AUTOGROW_V3") {
            input.hidden = true;
            continue;
        }
        const picture = PICTURE_SOCKET.exec(input.name);
        if (picture) {
            pictureSlots.push({ input, index: Number(picture[1]) });
            continue;
        }
        const audio = AUDIO_SOCKET.exec(input.name);
        if (audio || input.name === "reference_audio") {
            audioSlots.push({ input, index: audio ? Number(audio[1]) + 1 : 0 });
            continue;
        }
        const video = VIDEO_SOCKET.exec(input.name);
        if (video || input.name === "reference_video") {
            videoSlots.push({ input, index: video ? Number(video[1]) + 1 : 0 });
        }
    }
    pictureSlots.sort((a, b) => a.index - b.index);
    let connectedIndex = 0;
    const prefix = BATCH_REFERENCES.has(node.type) ? "Image Input " : "Picture ";
    const connected = new Map();
    for (const { input, index } of pictureSlots) {
        if (input.link != null) connected.set(input.link, index);
        input.label = input.link == null ? "Add Reference Picture" : prefix + (++connectedIndex);
    }
    presentSlots(node, PICTURE_SLOTS, connected);
    audioSlots.sort((a, b) => a.index - b.index);
    // A guide soundtrack can precede these clips in the model's <Audio N> tags.
    const audioLabel = REF2VA_NODES.has(node.type) ? "Reference Audio " : "Audio ";
    let nextAudio = 1;
    const hasAudio = audioSlots.some(({ input }) => input.link != null);
    for (const { input, index } of audioSlots) {
        if (index > 0) input.hidden = !hasAudio;
        input.label = input.link == null ? "Add Reference Audio" : audioLabel + nextAudio++;
    }
    videoSlots.sort((a, b) => a.index - b.index);
    let nextVideo = 1;
    // A subgraph can take the whole group of sockets. Its videos are not known here, so they count as connected.
    const group = node.inputs?.some(input => input.name === "additional_reference_videos" && input.link != null);
    const hasVideo = group || videoSlots.some(({ input }) => input.link != null);
    const videos = new Map();
    for (const { input, index } of videoSlots) {
        if (index > 0) input.hidden = !hasVideo;
        if (input.link != null) videos.set(input.link, index);
        input.label = input.link == null ? "Add Reference Video" : "Video " + nextVideo++;
    }
    presentSlots(node, VIDEO_SLOTS, videos);
    // One area for all videos. While hidden, the widget keeps its value and its place in the saved workflow.
    const area = node.widgets?.find(widget => widget.name === "video_megapixels");
    if (area && area.hidden !== !hasVideo) {
        area.hidden = !hasVideo;
        node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
    }
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "Mie.TelaRef2VAReferences",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!REFERENCE_NODES.has(nodeData.name)) return;
        if (nodeData.name === "MieTelaCreateRefMod") {
            const original = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (output) {
                original?.apply(this, arguments);
                const message = output?.text?.[0];
                if (message) app.extensionManager?.toast?.add({
                    severity: "success", summary: "Tela Create RefMod", detail: message, life: 6000,
                });
            };
        }
        for (const hook of ["onNodeCreated", "onConfigure", "onConnectionsChange"]) {
            const original = nodeType.prototype[hook];
            nodeType.prototype[hook] = function (...args) {
                const result = original?.apply(this, args);
                if (hook === "onConfigure") this.mieTelaSlots = undefined;  // Loaded settings already fit their sockets.
                queueMicrotask(() => presentReferences(this));
                return result;
            };
        }
    },
});
