// Run with node tests/test_workflows.mjs. ComfyUI supplies app/api in the browser.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { runInNewContext } from "node:vm";

const read = path => readFileSync(new URL(path, import.meta.url), "utf8");
let extension;
const app = { registerExtension(ext) { extension = ext; } };
{
    const requests = [];
    const api = { async fetchApi(url, options) {
        requests.push([url, options.headers["X-Mie-Tela-Token"]]);
        return { ok: requests.length > 1, status: 503 };
    } };
    const source = read("../js/runtime_status.js");
    const ctx = { api, AbortSignal };
    runInNewContext(source.slice(source.indexOf("function downloadControl("), source.indexOf("function showProgress(")), ctx);
    const panel = { transfer: { hidden: true }, stopDownload: {}, cancelError: {} };
    const node = { size: [360], computeSize: () => [360, 150], setSize() {}, setDirtyCanvas() {} };
    const render = (phase, token) => ctx.downloadControl(node, panel, {phase, token});
    render("download"); // A second tab can watch, but cannot cancel.
    assert.equal(panel.transfer.hidden, true);
    render("connecting", "job-1");
    assert.equal(panel.transfer.hidden, false);
    await panel.stopDownload.onclick();
    assert.equal(panel.stopDownload.disabled, false);
    assert.match(panel.cancelError.textContent, /503/);
    await panel.stopDownload.onclick();
    render("download", "job-1");
    assert.equal(panel.stopDownload.disabled, true);
    assert.deepEqual(requests[1], ["/mie/tela/check-runtime?action=cancel_download", "job-1"]);
    render("cancelling");
    assert.equal(panel.transfer.hidden, true);
    render("download", "job-2");
    assert.equal(panel.stopDownload.disabled, false);
    render("checksum");
    assert.equal(panel.transfer.hidden, true);
    assert.equal(panel.stopDownload.onclick, null);
    render("connecting", "job-2"); // GitHub follows a mirror that delivered another file.
    assert.equal(panel.transfer.hidden, false);
    assert.equal(panel.stopDownload.disabled, false);
}
{
    const name = "MieTelaLoadLatentFromOutput";
    const options = ["Select a .latent file", "video.latent", "audio.latent", "new.latent"];
    const api = { async fetchApi(url) {
        assert.equal(url, "/object_info/" + name);
        return { ok: true, json: async () => ({ [name]: { input: { required: { latent: ["COMBO", { options }] } } } }) };
    } };
    runInNewContext(read("../js/output_latent.js").replace(/^import .*;$/gm, ""), { app, api });
    class Loader {
        type = name;
        addWidget(type, name, value, callback) {
            return this.button = { type, name, callback };
        }
        setDirtyCanvas() {}
    }
    extension.beforeRegisterNodeDef(Loader, { name });
    const graph = { _nodes: [new Loader(), new Loader()] };
    for (const [i, node] of graph._nodes.entries()) {
        node.graph = graph;
        node.widgets = [{ name: "latent", value: options[i + 1], options: { values: [] } }];
        node.onNodeCreated();
        assert.equal(node.button.serialize, false);
    }
    await graph._nodes[0].button.callback();
    for (const [i, node] of graph._nodes.entries()) {
        assert.deepEqual([...node.widgets[0].options.values], options);
        assert.equal(node.widgets[0].value, options[i + 1]);
    }
}
{
    let refs;
    runInNewContext(read("../js/ref2va_references.js").replace(/^import .*;$/gm, ""), {
        app: { registerExtension(ext) { refs = ext; } }, queueMicrotask: fn => fn(),
    });
    for (const name of ["MieTelaRef2VAReferences", "MieTelaRef2VAReferencesV2", "MieTelaRef2VASampler", "MieTelaCreateRefMod"]) {
        class Node {}
        refs.beforeRegisterNodeDef(Node, { name });
        const node = Object.assign(new Node(), {type: name, inputs: [
            {name: "reference_audio", link: 1},
            {name: "additional_reference_audio.audio_0", link: null},
            {name: "additional_reference_audio.audio_1", link: 2},
        ]});
        node.onConfigure();
        const prefix = name === "MieTelaCreateRefMod" ? "Audio " : "Reference Audio ";
        assert.deepEqual(node.inputs.map(i => i.label), [prefix + 1, "Add Reference Audio", prefix + 2]);
        node.inputs[0].link = null;
        node.onConnectionsChange();
        assert.equal(node.inputs[2].label, prefix + 1);
        // Connected sockets count by their number, whatever the order of the list.
        node.inputs = [10, 0, 2].map((i, link) => ({ name: `additional_reference_audio.audio_${i}`, link }));
        node.onConfigure();
        assert.deepEqual(node.inputs.map(i => i.label), [prefix + 3, prefix + 1, prefix + 2]);
        // Without a video, the further video sockets carry the hidden flag, like those for audio. ComfyUI's front end
        // (1.62) ignores the flag on sockets and shows one of them. A node saved by an older version has none.
        node.inputs = [
            { name: "additional_reference_videos", type: "COMFY_AUTOGROW_V3", link: null },
            ...[10, 0, 2].map(i => ({ name: `additional_reference_videos.video_${i}`, link: null })),
            { name: "reference_video", link: null },
        ];
        const empty = "Add Reference Video";
        for (const [links, labels] of [
            [[null, null, null, null], [empty, empty, empty, empty]],
            [[null, null, null, 1], [empty, empty, empty, "Video 1"]],
            [[4, null, 3, 1], ["Video 3", empty, "Video 2", "Video 1"]],
            [[4, null, 3, null], ["Video 2", empty, "Video 1", empty]],
        ]) {
            links.forEach((link, i) => { node.inputs[i + 1].link = link; });
            node.onConnectionsChange();
            const hidden = links.every(link => link === null);
            assert.deepEqual(node.inputs.map(i => !!i.hidden), [true, hidden, hidden, hidden, false]);
            assert.deepEqual(node.inputs.slice(1).map(i => i.label), labels);
        }
        node.inputs = [{ name: "reference_video", link: 1 }];
        node.onConfigure();
        assert.equal(node.inputs[0].label, "Video 1");
        // Video Megapixels shows with any connected video. Its value and its place in the saved workflow stay.
        const area = { name: "video_megapixels", value: .46 };
        node.widgets = [{ name: "video_audio", value: "Ignore" }, { name: "persona_pack", value: "" }, area];
        node.size = [345, 300];
        node.computeSize = () => [200, area.hidden ? 300 : 324];
        node.setSize = size => { node.size = size; };
        node.inputs = [{ name: "reference_video", link: null }, { name: "additional_reference_videos.video_0", link: null }];
        for (const [links, height] of [[[null, null], 300], [[1, null], 324], [[null, 2], 324], [[null, null], 324]]) {
            links.forEach((link, i) => { node.inputs[i].link = link; });
            node.onConnectionsChange();
            assert.equal(area.hidden, links.every(link => link === null));
            assert.deepEqual([...node.size], [345, height]);
            assert.deepEqual(node.widgets.map(w => [w.name, w.value]),
                [["video_audio", "Ignore"], ["persona_pack", ""], ["video_megapixels", .46]]);
            assert(!node.widgets[0].hidden && !node.widgets[1].hidden);
        }
        // A subgraph can take the whole group of sockets. Its videos are not known here, so the control shows.
        node.inputs = [{ name: "reference_video", link: null },
                       { name: "additional_reference_videos", type: "COMFY_AUTOGROW_V3", link: 9 }];
        node.onConnectionsChange();
        assert.equal(area.hidden, false);
        delete node.widgets;
    }
    // The per-picture controls follow the picture sockets on References V2; Megapixels only for custom.
    class SlotNode {
        size = [300, 200];
        computeSize() { return [300, 100]; }
        setSize(size) { this.size = size; }
    }
    refs.beforeRegisterNodeDef(SlotNode, { name: "MieTelaRef2VAReferencesV2" });
    const node = Object.assign(new SlotNode(), { type: "MieTelaRef2VAReferencesV2", inputs: [
        { name: "reference_images", type: "COMFY_AUTOGROW_V3" },
        { name: "reference_images.ref_image_0", link: 5 },
        { name: "reference_images.ref_image_1", link: null },
    ], widgets: [{ name: "video_audio", value: "Ignore" }, { name: "persona_pack", value: "" }] });
    for (let i = 0; i < 9; i++) {
        node.widgets.push({ name: `size_mode_${i}`, value: "auto", label: `Picture ${i + 1} Size` },
                          { name: `megapixels_${i}`, value: 1 }, { name: `prompt_only_${i}`, value: false });
    }
    const names = node.widgets.map(w => w.name);
    node.onNodeCreated();
    const visible = () => node.widgets.filter(w => !w.hidden).map(w => w.name);
    assert.deepEqual(visible(), ["video_audio", "persona_pack", "size_mode_0", "prompt_only_0"]);
    assert.equal(node.inputs[1].label, "Picture 1");
    assert.equal(node.size[1], 100);
    node.widgets[2].value = "custom";
    node.widgets[2].callback("custom");
    assert.deepEqual(visible(), ["video_audio", "persona_pack", "size_mode_0", "megapixels_0", "prompt_only_0"]);
    node.inputs[2].link = 6;
    node.inputs.push({ name: "reference_images.ref_image_2", link: null });
    node.onConnectionsChange();
    assert.deepEqual(visible(), ["video_audio", "persona_pack", "size_mode_0", "megapixels_0", "prompt_only_0",
                                 "size_mode_1", "prompt_only_1"]);
    // Without the first picture, ComfyUI moves the second one up with its link id. Its settings go along.
    const slot = i => ["size_mode", "megapixels", "prompt_only"].map(name => node.widgets.find(w => w.name === `${name}_${i}`).value);
    node.widgets.find(w => w.name === "prompt_only_1").value = true;
    node.inputs[1].link = null;
    node.onConnectionsChange();
    assert.deepEqual([slot(0), slot(1)], [["custom", 1, false], ["auto", 1, true]]);
    node.inputs[1].link = 6;
    node.inputs[2].link = null;
    node.onConnectionsChange();
    assert.deepEqual([slot(0), slot(1)], [["auto", 1, true], ["auto", 1, false]]);
    assert.deepEqual(visible(), ["video_audio", "persona_pack", "size_mode_0", "prompt_only_0"]);
    // Loading a workflow never moves its settings, and a new link in the same socket keeps them.
    node.inputs[1].link = null;
    node.inputs[2].link = 6;
    node.onConfigure();
    assert.deepEqual([slot(0), slot(1)], [["auto", 1, true], ["auto", 1, false]]);
    assert.deepEqual(visible(), ["video_audio", "persona_pack", "size_mode_1", "prompt_only_1"]);
    node.inputs[1].link = 7;
    node.onConnectionsChange();
    assert.deepEqual([slot(0), slot(1)], [["auto", 1, true], ["auto", 1, false]]);
    // A wire dragged to another socket has a new link id and the same source: its settings go along.
    const sources = { 6: 2, 7: 1, 8: 1 };
    node.getInputLink = i => {
        // The frontend throws for a copied or removed node, which has no links left.
        assert(node.inputs[i].link != null);
        return { origin_id: sources[node.inputs[i].link], origin_slot: 0 };
    };
    node.widgets.find(w => w.name === "size_mode_1").value = "max";
    node.onConnectionsChange();
    node.inputs[1].link = null;
    node.inputs[3].link = 8;
    node.onConnectionsChange();
    assert.deepEqual([slot(0), slot(1), slot(2)], [["auto", 1, false], ["max", 1, false], ["auto", 1, true]]);
    // Behind an empty socket the controls are named like their sockets.
    assert.deepEqual([1, 2].map(i => node.widgets.find(w => w.name === `size_mode_${i}`).label), ["Picture 1 Size", "Picture 2 Size"]);
    // A subgraph can take the whole group of sockets. Its pictures are not known here, so every slot shows.
    node.inputs = [{ name: "reference_images", type: "COMFY_AUTOGROW_V3", link: 9 }];
    node.onConnectionsChange();
    assert.deepEqual(visible().slice(2), Array.from({ length: 9 }, (_, i) => [`size_mode_${i}`, `prompt_only_${i}`]).flat());
    assert.equal(node.widgets.find(w => w.name === "size_mode_8").label, "Picture 9 Size");
    assert.deepEqual(node.widgets.map(w => w.name), names);
    // The per-video controls work alike. Slot 0 is Reference Video, which ComfyUI never moves.
    const clips = Object.assign(new SlotNode(), { type: "MieTelaRef2VAReferencesV2", inputs: [
        { name: "reference_video", link: null },
        { name: "additional_reference_videos", type: "COMFY_AUTOGROW_V3", link: null },
        ...[0, 1, 2].map(i => ({ name: `additional_reference_videos.video_${i}`, link: null })),
    ], widgets: [{ name: "video_megapixels", value: 0 }] });
    for (let i = 0; i < 16; i++) {
        clips.widgets.push({ name: `video_megapixels_${i}`, value: 0, label: `Video ${i + 1} Megapixels` },
                           { name: `video_prompt_only_${i}`, value: false, label: `Video ${i + 1} Prompt Only` });
    }
    const order = clips.widgets.map(w => w.name);
    const shown = () => clips.widgets.filter(w => !w.hidden).map(w => w.label ?? w.name);
    const named = (...numbers) => ["video_megapixels", ...numbers.flatMap(n => [`Video ${n} Megapixels`, `Video ${n} Prompt Only`])];
    const settings = i => [`video_megapixels_${i}`, `video_prompt_only_${i}`].map(name => clips.widgets.find(w => w.name === name));
    const values = (...slots) => slots.map(i => settings(i).map(w => w.value));
    const connect = (...links) => {
        [0, 2, 3, 4].forEach((input, i) => { clips.inputs[input].link = links[i] ?? null; });
        clips.onConnectionsChange();
    };
    clips.onNodeCreated();
    assert.deepEqual(shown(), []);
    connect(1, 2, 3);
    assert.deepEqual(shown(), named(1, 2, 3));
    [[0, .1, false], [1, .2, false], [2, .3, true]].forEach(([i, area, promptOnly]) => {
        [area, promptOnly].forEach((value, j) => { settings(i)[j].value = value; });
    });
    // Without the second video, the third one moves up, and its settings go along.
    connect(1, null, 3);
    connect(1, 3);
    assert.deepEqual(values(0, 1, 2), [[.1, false], [.3, true], [0, false]]);
    assert.deepEqual(shown(), named(1, 2));
    // Without the first video, the other one stays in its socket and becomes Video 1.
    connect(null, 3);
    assert.deepEqual(values(0, 1), [[.1, false], [.3, true]]);
    assert.deepEqual(shown(), named(1));
    assert.equal(settings(1)[0].label, "Video 1 Megapixels");
    clips.onConfigure();
    assert.deepEqual(values(0, 1), [[.1, false], [.3, true]]);
    // Dragged to Reference Video, the wire has a new link id and the same source.
    clips.getInputLink = i => ({ origin_id: { 3: 30, 4: 30, 5: 50 }[clips.inputs[i].link], origin_slot: 0 });
    clips.onConnectionsChange();
    connect(4);
    assert.deepEqual(values(0, 1), [[.3, true], [0, false]]);
    connect(4, 5);
    assert.deepEqual(values(0, 1), [[.3, true], [0, false]]);
    // A subgraph can take all sockets of the group, but not Reference Video.
    connect(4);
    clips.inputs[1].link = 9;
    clips.onConnectionsChange();
    assert.deepEqual(shown(), named(...Array.from({ length: 16 }, (_, i) => i + 1)));
    connect();
    assert.deepEqual(shown(), named(...Array.from({ length: 15 }, (_, i) => i + 1)));
    assert.equal(settings(0)[0].hidden, true);
    assert.deepEqual(clips.widgets.map(w => w.name), order);
    // The original References node has no slot widgets and keeps working without them.
    class PlainNode {}
    refs.beforeRegisterNodeDef(PlainNode, { name: "MieTelaRef2VAReferences" });
    const plain = Object.assign(new PlainNode(), { type: "MieTelaRef2VAReferences",
        inputs: [{ name: "reference_images.ref_image_0", link: 1 }], widgets: [{ name: "persona_pack", value: "" }] });
    plain.onConfigure();
    assert.equal(plain.inputs[0].label, "Picture 1");
    assert.equal(plain.widgets[0].hidden, undefined);
}
runInNewContext(read("../js/sampler_steps.js").replace(/^import .*;$/gm, ""), { app, api: {} });
let migration;
{
    const events = {};
    const image = { style: {}, removeAttribute(key) { delete this[key]; } };
    const node = {
        type: "MieTelaImageV2", size: [460, 750],
        addDOMWidget: () => ({}), setSize() {}, computeSize() { return this.size; }, setDirtyCanvas() {},
    };
    runInNewContext(read("../js/sampler_steps.js").replace(/^import .*;$/gm, ""), {
        app: { registerExtension(ext) { ext.setup(); }, graph: { getNodeById: () => node } },
        api: { addEventListener(name, fn) { events[name] = fn; } },
        document: { createElement: () => image },
    });
    events.mie_tela_live_preview({detail: {node_id: "5", mime: "image/jpeg", data: "test"}});
    assert.equal(image.src, "data:image/jpeg;base64,test");
    events.execution_start();
    assert.equal(image.src, undefined);
}
runInNewContext(read("../js/structured_inputs.js").replace(/^import .*;$/gm, ""), {
    app: { registerExtension(ext) { migration = ext; } },
});
for (const [type, values] of [
    ["RuntimeSettings", ["auto", "7230MiB", "spark", true, "Automatic", "default", "48GB", "65%", "host"]],
    ["RuntimeSettings", ["12gb", "", "default", false]],
    ["UpscalerOptions", ["m", "d", "2", "default", "0", "RelayVSR", "0", ""]],
    ["Ref2VAFramePins", ["0,12"]],
]) {
    const node = { type: "MieTela" + type, widgets_values: values, inputs: [{link: 72}] };
    const saved = JSON.stringify(node);
    migration.beforeConfigureGraph({nodes: [node]});
    assert.equal(JSON.stringify(node), saved);
}
for (const [type, old, expected] of [
    ["IdeogramImageV2", ["p", "match first picture", 1024, 1024, 12, 42, "fixed"],
        ["p", "match first picture", 1024, 1024, 12, 42, "fixed"]],
    ["IdeogramImageV2", ["p", "match first picture", 12, 42, "fixed"],
        ["p", "match first picture", 1024, 1024, 12, 42, "fixed"]],
    ["ViggleRemakeV2", ["p", "320x192", 22, 42, "fixed"],
        ["p", "", 22, 42, "fixed", "Custom", .5, 320, 192]],
    ["ViggleRemakeV2", ["p", "0.57mp", 22, 42, "fixed"],
        ["p", "", 22, 42, "fixed", "Megapixels", .57, 960, 544]],
    ["ViggleRemakeV2", ["p", "", 22, 42, "fixed"],
        ["p", "", 22, 42, "fixed", "Tela Default", .5, 960, 544]],
    ["ViggleRemakeV2", ["p", "Match Source", 22, 42, "fixed"],
        ["p", "", 22, 42, "fixed", "Match Source", .5, 960, 544]],
    ["ViggleRemakeV2", ["p", "Custom", 544, 960, 22, 42, "fixed"],
        ["p", "", 22, 42, "fixed", "Custom", .5, 544, 960]],
]) {
    const node = { type: "MieTela" + type, widgets_values: old };
    for (let i = 0; i < 2; i++) {
        migration.beforeConfigureGraph({ nodes: [node] });
        assert.deepEqual([...node.widgets_values], expected);
        assert.deepEqual(Object.values(node.widgets_values_named), expected);
    }
}
// 0.26.0 saved 9 (V2) and 17 (V1) values. Guide Megapixels is one more at the end. Both load as they are.
for (const guide of [[], [0], [0.28]]) {
    const size = ["Custom", .5, 960, 544, ...guide];
    for (const [type, widgets_values] of [
        ["ViggleRemakeV2", ["p", "", 22, 42, "fixed", ...size]],
        ["ViggleRemake", ["m", "te", "v", "a", "swap", "p", "", 22, 42, "fixed", "", "", "auto", ...size]],
    ]) {
        const node = { type: "MieTela" + type, widgets_values };
        const saved = JSON.stringify(node);
        migration.beforeConfigureGraph({ nodes: [node] });
        assert.equal(JSON.stringify(node), saved);
    }
}
for (const name of ["MieTelaViggleRemake", "MieTelaViggleRemakeV2"]) {
    class ViggleNode {
        size = [460, 470];
        widgets = [["size", ""], ["size_mode", "Megapixels"], ["megapixels", .5], ["width", 960], ["height", 544],
                   ["guide_megapixels", 0]].map(([name, value]) => ({ name, value }));
        computeSize() { return this.size; }
        setSize(size) { this.size = size; }
        setDirtyCanvas() {}
    }
    migration.beforeRegisterNodeDef(ViggleNode, { name });
    const node = new ViggleNode();
    node.onNodeCreated();
    const [size, mode] = node.widgets;
    const visible = () => node.widgets.filter(w => !w.hidden).map(w => w.name);
    for (const [value, shown] of [["Megapixels", ["megapixels"]], ["Match Source", []],
                                  ["Custom", ["width", "height"]], ["Tela Default", []]]) {
        mode.value = value;
        mode.callback(value);
        assert.deepEqual(visible(), ["size_mode", ...shown, "guide_megapixels"]);
    }
    size.value = "320x192";
    size.callback(size.value);
    assert.deepEqual(visible(), ["size", "guide_megapixels"]);
}
const externalSize = {type: "MieTelaViggleRemakeV2", inputs: [{name: "size", link: 9}],
    widgets_values: ["edit", "320x192", 22, 42, "fixed"]};
migration.beforeConfigureGraph({definitions: {subgraphs: [{nodes: [externalSize]}]}});
assert.equal(externalSize.widgets_values_named.size, "320x192");
assert.equal(externalSize.inputs[0].link, 9);
const graphs = readdirSync(new URL("../example_workflows/", import.meta.url)).filter(s => s.endsWith(".json"));
for (const file of graphs) assert(!file.endsWith("🐑.json"), file);
const workflowIds = graphs.map(file => JSON.parse(read("../example_workflows/" + file)).id);
assert(workflowIds.every(Boolean) && new Set(workflowIds).size === graphs.length, "Unique workflow IDs");
for (const doc of ["README.md", "README_CN.md"]) {
    const links = [...read("../" + doc).matchAll(/\]\(example_workflows\/([^)]+\.json)\)/g)];
    const files = new Set(links.map(match => decodeURIComponent(match[1])));
    assert.deepEqual(files, new Set(graphs), doc + " example links");
}
// Older V1 examples saved Video Shift and Prompt before the optional VRAM budget.
for (const type of ["MieTelaFL2VASampler", "MieTelaRef2VASampler"]) {
    const values = ["model", "encoder", "video", "audio", "empty latent", "pika_6", 6, 1, 42, "fixed"];
    const node = { type, widgets_values: [...values, 12, "prompt", "8gb"] };
    extension.beforeConfigureGraph({ nodes: [node] });
    assert.deepEqual(node.widgets_values, [...values, "8gb", 12, "prompt"]);
}
let samplers = 0, links = 0;
for (const type of ["MieTelaFL2VASampler", "MieTelaRef2VASampler", "MieTelaRuntimeSettings"]) {
    for (const value of ["Follow Server Default", "Automatic", "Release After Run"]) {
        const widgets = [{name: "prompt", value}, {name: "residency_policy", value}];
        extension.loadedGraphNode({type, widgets});
        assert.equal(widgets[0].value, value);
        assert.equal(widgets[1].value, value === "Follow Server Default" ? "Automatic" : value);
    }
}
class SettingsNode {
    size = [300, 200];
    computeSize() { return this.size; }
    setSize(size) { this.size = size; }
}
class NativeUpscaleNode extends SettingsNode {}
extension.beforeRegisterNodeDef(NativeUpscaleNode, { name: "MieTelaNativeUpscaleSettings" });
const up = new NativeUpscaleNode();
const controls = ["upscale_model", "mode", "scale", "refine_denoise", "low_res_steps", "high_res_steps", "split_sigma",
                  "refine_steps", "refine_sampler"];
// Keep this list bound to the widget order the published example saved; the Python schema order behind it
// is pinned in tests/test_tela_0526.py (SettingsNodeTests).
const nativeExample = JSON.parse(read("../example_workflows/Tela Native Upscale V2.json"))
    .nodes.find(n => n.type === "MieTelaNativeUpscaleSettings");
assert.deepEqual(controls, Object.keys(nativeExample.widgets_values_named));
for (const type of ["MieTelaNativeUpscaleSettings", "MieTelaRefVSRSettings"]) {
    class Stage2 extends SettingsNode {}
    extension.beforeRegisterNodeDef(Stage2, { name: type });
    const node = new Stage2();
    const refvsr = type === "MieTelaRefVSRSettings";
    const mode = {name: "mode", value: "M+N"};
    const policy = {name: "stage2_spark_warmup_mode", value: "default"};
    const ratio = {name: "stage2_spark_warmup", value: 0};
    node.widgets = refvsr ? [policy, ratio] : [mode, policy, ratio];
    node.onNodeCreated();
    assert.equal(policy.hidden, false);
    assert.equal(ratio.hidden, true);
    policy.value = "Custom";
    policy.callback();
    assert.equal(ratio.hidden, false);
    if (!refvsr) {
        for (mode.value of ["off", "upscale_only", "same_size", "M+N", "denoise"]) {
            mode.callback();
            assert.equal(policy.hidden, ["off", "upscale_only"].includes(mode.value));
            assert.equal(ratio.hidden, policy.hidden);
        }
    }
    policy.value = "default";
    node.onConfigure();
    assert.equal(ratio.hidden, true);
    assert.equal(ratio.value, 0);
}
up.widgets = controls.map(name => ({name}));
up.onNodeCreated();
for (const mode of ["M+N", "off", "denoise", "upscale_only", "same_size", "M+N"]) {
    up.widgets[1].value = mode;
    up.widgets[1].callback(mode);
    up.onConfigure();
    const refines = ["denoise", "same_size"].includes(mode);
    assert.equal(up.widgets[0].hidden, ["off", "same_size"].includes(mode));
    assert.equal(up.widgets[2].hidden, ["off", "same_size"].includes(mode));
    assert.equal(up.widgets[3].hidden, !refines);
    assert.equal(up.widgets[4].hidden, mode !== "M+N");
    assert.equal(up.widgets[5].hidden, mode !== "M+N");
    assert.equal(up.widgets[6].hidden, mode !== "M+N");
    assert.equal(up.widgets[7].hidden, !refines);
    assert.equal(up.widgets[8].hidden, !(mode === "M+N" || refines));
    assert.deepEqual(up.widgets.map(w => w.name), controls);
}
// The seven original controls keep these hidden flags per mode, by widget index. Because `controls` is
// checked against the example's saved widgets_values_named above, this guards the example's saved order
// and the hidden-flag logic in web/; the Python-side schema order is pinned in tests/test_tela_0526.py.
const expectedHidden = {
    upscale_only: [false, false, false, true, true, true, true],
    "M+N": [false, false, false, true, false, false, false],
    off: [true, false, true, true, true, true, true],
    denoise: [false, false, false, false, true, true, true],
    same_size: [true, false, true, false, true, true, true],
};
for (const [mode, hidden] of Object.entries(expectedHidden)) {
    up.widgets[1].value = mode;
    up.onConfigure();
    assert.deepEqual(up.widgets.slice(0, 7).map(w => !!w.hidden), hidden, mode);
}
// Workflows saved before refine_steps / refine_sampler hold seven values. ComfyUI assigns them positionally,
// so the first seven widgets receive the saved values while the two new ones keep their defaults.
const legacyUp = new NativeUpscaleNode();
legacyUp.widgets = controls.map(name => ({name}));
legacyUp.onNodeCreated();
const legacyValues = ["up.safetensors", "denoise", 2, 0.2, 4, 2, 0];
legacyValues.forEach((value, i) => { legacyUp.widgets[i].value = value; });
legacyUp.widgets[7].value = 0;
legacyUp.widgets[8].value = "same";
legacyUp.onConfigure();
assert.deepEqual(legacyUp.widgets.map(w => w.value), [...legacyValues, 0, "same"]);
assert.deepEqual(legacyUp.widgets.map(w => w.name), controls);
assert.deepEqual(legacyUp.widgets.map(w => !!w.hidden), [...expectedHidden.denoise, false, false]);
class SpectralNode extends SettingsNode {}
extension.beforeRegisterNodeDef(SpectralNode, { name: "MieTelaSpectralSettings" });
const spectral = new SpectralNode();
spectral.widgets = ["mode", "delta", "min_scale", "fixed_schedule"].map(name => ({ name }));
spectral.onNodeCreated();
for (const mode of ["on", "fixed", "off", "speed", "speed fixed", "on"]) {
    spectral.widgets[0].value = mode;
    spectral.widgets[0].callback(mode);
    assert.deepEqual(spectral.widgets.map(w => !!w.hidden),
        [false, ...Array(2).fill(!["on", "speed"].includes(mode)), !mode.endsWith("fixed")]);
}
// Only pika_6 has a fixed schedule. Every other sampler leaves Steps and Denoise as the workflow saved them.
for (const name of ["MieTelaFL2VASamplerV2", "MieTelaRef2VASamplerV2", "MieTelaSegmentSamplerV1"]) {
    class SamplerNode extends SettingsNode {}
    extension.beforeRegisterNodeDef(SamplerNode, { name });
    const node = new SamplerNode();
    const [sampler, steps, denoise] = node.widgets = [
        { name: "sampler", value: "euler" }, { name: "steps", value: 9 }, { name: "denoise", value: 0.3 },
    ];
    node.onNodeCreated();
    for (const value of ["res_multistep", "dpmpp_2m", "res_2s", "er_sde", "euler_ancestral", "dpmpp_2m_sde", "dpmpp_3m_sde"]) {
        for (const [picked, state] of [[value, [9, 0.3, false, false]], ["pika_6", [6, 1, true, true]]]) {
            sampler.value = picked;
            sampler.callback(picked);
            node.onConfigure();
            assert.deepEqual([steps.value, denoise.value, steps.disabled, denoise.disabled], state, `${name} ${picked}`);
        }
        [steps.value, denoise.value] = [9, 0.3];
    }
}
class ImageNode {}
extension.beforeRegisterNodeDef(ImageNode, { name: "MieTelaImage" });
const imageNode = new ImageNode();
const order = ["checkpoint", "text_encoder", "image_vae", "prompt", "width", "height", "steps",
               "seed", "control_after_generate", "sampler", "vram_budget"];
imageNode.widgets = [...order, "video_vae"].map(name => ({ name }));
imageNode.onNodeCreated();
assert.deepEqual(imageNode.widgets.map(w => w.name), [...order.slice(0, 3), "video_vae", ...order.slice(3)]);
for (const tail of [[], ["my-video.safetensors"]]) {
    const old = ["m", "t", "i", "edit", 1024, 768, 0, 42, "fixed", "euler", "8gb"];
    const legacy = { type: "MieTelaImage", widgets_values: [...old, ...tail] };
    extension.beforeConfigureGraph({ nodes: [legacy] });
    assert.deepEqual(legacy.widgets_values, [...old.slice(0, 3), tail[0] ?? "auto", ...old.slice(3)]);
}
for (const file of graphs) {
    const graph = JSON.parse(read("../example_workflows/" + file));
    // ComfyUI's clipboard accepts an omitted slot_index, but rejects null on paste.
    for (const node of graph.nodes) {
        for (const slot of [...(node.inputs ?? []), ...(node.outputs ?? [])]) {
            assert.notEqual(slot.slot_index, null, `${file} node #${node.id} (${node.type}) ${slot.name}: omit null slot_index`);
        }
    }
    const isCrush = file === "Tela Ref2VA Crush Spectral Pika V2.json";
    const nodes = new Map(graph.nodes.map(node => [node.id, node]));
    assert.equal(nodes.size, graph.nodes.length, file);
    if (file === "Tela FL2VA Plato Key V2.json" || file === "Tela H3 Plato Key Two Stage V2.json") {
        const stages = file.includes("Two Stage") ? ["empty latent", "input latent"] : ["empty latent"];
        const samplers = graph.nodes.filter(n => /^MieTela(FL2VA|Ref2VA)SamplerV2$/.test(n.type));
        assert.deepEqual(samplers.map(n => n.widgets_values_named.start_from), stages);
        assert.equal(samplers[0].widgets_values_named.sampler, "pika_6");
        for (const sampler of samplers) {
            const model = nodes.get(graph.links.find(l => l[0] === sampler.inputs.find(i => i.name === "model").link)[1]);
            assert.equal(model.widgets_values_named.plato_key, "qwen3vl_2b_to_h3_32b_ridge.safetensors");
            assert.equal(model.widgets_values_named.text_encoder.replaceAll("\\", "/"), "Qwen3-VL-2B-Instruct/model.safetensors");
            assert.deepEqual(model.widgets_values, Object.values(model.widgets_values_named));
        }
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" &&
            /中文[\s\S]+plato_keys[\s\S]+English[\s\S]+plato_keys/.test(n.widgets_values[0])));
    }
    if (file === "Tela Ref2VA Video Audio V2.json") {
        const refs = graph.nodes.find(n => n.type === "MieTelaRef2VAReferencesV2");
        assert.equal(refs.widgets_values_named.video_audio, "Ignore");
        assert.deepEqual(refs.widgets_values, Object.values(refs.widgets_values_named));
        const socket = key => refs.inputs.find(p => p.name === key);
        const source = key => nodes.get(graph.links.find(l => l[0] === socket(key).link)[1]);
        assert.equal(source("reference_video").type, "LoadVideo");
        assert.equal(source("reference_audio").type, "LoadAudio");
        assert.equal(socket("source_audio").link, null);
        assert.match(graph.nodes.find(n => n.type === "PrimitiveStringMultiline").widgets_values[0], /<Audio 1>/);
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" && /中文[\s\S]+Include[\s\S]+English[\s\S]+Include/.test(n.widgets_values[0])));
    }
    if (file === "Tela Ref2VA Four Voices V2.json") {
        const refs = graph.nodes.find(n => n.type === "MieTelaRef2VAReferencesV2");
        const source = key => nodes.get(graph.links.find(l => l[0] === refs.inputs.find(p => p.name === key).link)[1]);
        const sockets = ["reference_audio", ...[0, 1, 2].map(i => `additional_reference_audio.audio_${i}`)];
        assert.deepEqual(sockets.map(key => source(key).widgets_values_named.audio), [1, 2, 3, 4].map(i => `voice-${i}.wav`));
        assert.deepEqual(refs.widgets_values, Object.values(refs.widgets_values_named));
        assert.match(graph.nodes.find(n => n.type === "PrimitiveStringMultiline").widgets_values[0],
            /<Audio 1>, <Audio 2>, <Audio 3> and <Audio 4>/);
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" && /中文[\s\S]+16[\s\S]+English[\s\S]+16/.test(n.widgets_values[0])));
    }
    if (file === "Tela Ref2VA Two Reference Videos V2.json") {
        const refs = graph.nodes.find(n => n.type === "MieTelaRef2VAReferencesV2");
        const source = key => nodes.get(graph.links.find(l => l[0] === refs.inputs.find(p => p.name === key).link)[1]);
        const videos = ["reference_video", "additional_reference_videos.video_0"].map(source);
        assert.deepEqual(videos.map(n => n.type), ["LoadVideo", "LoadVideo"]);
        assert.match(videos[0].title, /Person/);
        assert.match(videos[1].title, /Place/);
        assert.equal(refs.widgets_values_named.video_megapixels, 0.23);
        assert.deepEqual(Object.keys(refs.widgets_values_named), [
            "video_audio", "persona_pack", "lock_start_s", "lock_end_s",
            ...Array.from({ length: 9 }, (_, i) => [`size_mode_${i}`, `megapixels_${i}`, `prompt_only_${i}`]).flat(),
            "video_megapixels",
            ...Array.from({ length: 16 }, (_, i) => [`video_megapixels_${i}`, `video_prompt_only_${i}`]).flat(),
        ]);
        assert.deepEqual(refs.widgets_values.slice(31, 36), [0.23, 0, false, 0.12, false]);
        assert.deepEqual(refs.widgets_values.slice(36), Array.from({ length: 14 }, () => [0, false]).flat());
        assert.deepEqual(refs.widgets_values, Object.values(refs.widgets_values_named));
        assert.match(graph.nodes.find(n => n.type === "PrimitiveStringMultiline").widgets_values[0],
            /<Video 1> only for the woman[\s\S]+<Video 2> only for the street[\s\S]+Do not use the background of <Video 1>/);
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" && /中文[\s\S]+<Video 2>[\s\S]+English[\s\S]+<Video 2>/.test(n.widgets_values[0])));
    }
    if (file === "Tela Create RefMod.json") {
        const find = type => graph.nodes.find(n => n.type === type);
        const create = find("MieTelaCreateRefMod");
        const source = key => nodes.get(graph.links.find(l => l[0] === create.inputs.find(p => p.name === key).link)[1]);
        assert.equal(source("reference_images.ref_image_0"), find("ResizeImageMaskNode"));
        assert.equal(source("reference_audio"), find("LoadAudio"));
        assert.deepEqual(create.widgets_values, Object.values(create.widgets_values_named));
        assert.deepEqual(create.outputs.map(o => o.name), ["options", "filename"]);
        assert.match(find("MarkdownNote").widgets_values[0], /中文[\s\S]+English/);
    }
    if (file === "Tela Ref2VA RefMod Two Stage V2.json") {
        const samplers = graph.nodes.filter(n => n.type === "MieTelaRef2VASamplerV2");
        const first = samplers.find(n => n.widgets_values_named.start_from === "empty latent");
        const second = samplers.find(n => n.widgets_values_named.start_from === "input latent");
        const source = (node, name, slot = 0) => {
            const id = node.inputs.find(input => input.name === name).link;
            const edge = graph.links.find(link => link[0] === id);
            assert.equal(edge[2], slot, name);
            return nodes.get(edge[1]);
        };
        const refs = source(first, "options");
        assert.equal(refs.type, "MieTelaRefModOptions");
        assert.equal(source(second, "options"), refs);
        const upscale = source(second, "samples");
        assert.equal(upscale.type, "MiniMaxH3LatentUpscaleWithModel");
        assert.equal(source(upscale, "samples", 3), first);
        const video = graph.nodes.find(n => n.type === "CreateVideo");
        assert.equal(source(video, "audio", 1), first);
        assert.equal(source(video, "images", 2), second);
    }
    const refmodResume = file === "Tela Ref2VA RefMod Save and Resume.json";
    if (file === "Tela Segment Save and Resume.json" || refmodResume) {
        const byType = (type, mode) => graph.nodes.filter(n => n.type === type && n.mode === mode);
        const upstream = (n, input, slot = 0) => {
            const link = n.inputs.find(i => i.name === input)?.link;
            const edge = graph.links.find(e => e[0] === link);
            assert.equal(edge?.[2], slot, n.type + "." + input);
            return nodes.get(edge[1]);
        };
        for (const mode of [0, 2]) {
            const samplers = byType("MieTelaSegmentSamplerV1", mode);
            assert.equal(samplers.length, 1);
            if (refmodResume) {
                const refs = byType("MieTelaRefModOptions", 0);
                assert.equal(refs.length, 1);
                assert.equal(upstream(samplers[0], "options"), refs[0]);
                assert.equal(samplers[0].widgets_values_named.mode, "Ref2VA");
                assert.match(upstream(samplers[0], "model").widgets_values_named.checkpoint, /ref2va/i);
            }
            assert.equal(byType("SaveVideo", mode).length, 1);
            const saves = byType("SaveLatent", mode);
            assert.equal(saves.length, 2);
            for (const [slot, stream] of ["video", "audio"].entries()) {
                const save = saves.find(n => n.widgets_values[0].endsWith("_" + stream));
                const split = upstream(save, "samples", slot);
                assert.equal(split.type, "LTXVSeparateAVLatent");
                assert.equal(upstream(split, "av_latent", 2), samplers[0]);
            }
        }
        const [resume] = byType("MieTelaSegmentSamplerV1", 2);
        const pair = upstream(resume, "previous");
        assert.equal(pair.type, "LTXVConcatAVLatent");
        for (const stream of ["video", "audio"]) {
            const load = upstream(pair, stream + "_latent");
            assert.equal(load.type, "MieTelaLoadLatentFromOutput");
            assert.equal(load.mode, 2);
            assert.equal(load.widgets_values[0], "Select a .latent file");
            assert.equal(load.widgets_values_named.latent, load.widgets_values[0]);
            assert.match(load.title, new RegExp(stream, "i"));
        }
        const notes = byType("MarkdownNote", 0).map(n => n.widgets_values[0]);
        assert.ok(notes.some(text => text.includes("Refresh Latents") &&
            text.includes(refmodResume ? "Cinema_A_video_" : "A_video_")));
        assert.ok(notes.some(text => text.includes("input") && text.includes("原生") &&
            text.includes("built-in") && text.includes("Load Latent")));
        const overlap = upstream(resume, "history_frames");
        assert.equal(overlap.widgets_values[0], 39);
        assert.equal(upstream(byType("MieTelaJoinH3Segments", 2)[0], "overlap_frames"), overlap);
        assert.equal(resume.widgets_values_named.continuation_mode, "audio_video");
    }
    for (const image of graph.nodes.filter(n => n.type === "LoadImage")) {
        if (file === "Tela Ref2VA Picture Settings V2.json") continue;  // Tela sizes these pictures itself.
        const outgoing = graph.links.filter(([, from, slot]) => from === image.id && slot === 0);
        assert.equal(outgoing.length, 1, file + " share one resize per image");
        const resize = nodes.get(outgoing[0][3]);
        if (file === "Tela H3 Image Canvas V2.json") {
            assert.equal(resize.type, "MieTelaH3Canvas");
            assert.equal(resize.inputs.find(p => p.name === "source").link, outgoing[0][0]);
            const mask = resize.inputs.find(p => p.name === "mask");
            assert.deepEqual(graph.links.find(l => l[0] === mask.link).slice(1, 3), [image.id, 1]);
            continue; // Keep the painted mask and image in the same pixel grid.
        }
        assert.equal(resize.type, "ResizeImageMaskNode", file);
        assert.equal(resize.mode, 0, file);
        const megapixels = isCrush ? 0.92 : 1;
        assert.deepEqual(resize.widgets_values, ["scale total pixels", megapixels, "area"], file);
        assert.deepEqual(resize.widgets_values_named, {
            resize_type: "scale total pixels", "resize_type.megapixels": megapixels, scale_method: "area"
        }, file);
        assert.ok(resize.outputs[0].links.length > 0, file);
    }
    if (/FaceFix (YOLO|SAM3|Portrait) V2/.test(file)) {
        const find = type => graph.nodes.find(n => n.type === type);
        const source = (dst, key, slot = 0) => {
            const id = dst.inputs.find(p => p.name === key).link;
            const edge = graph.links.find(l => l[0] === id);
            assert.equal(edge?.[2], slot, file + " " + key);
            return nodes.get(edge[1]);
        };
        const canvas = find("MieTelaH3Canvas");
        assert.equal(canvas.widgets_values_named.facefix, true);
        assert.equal(canvas.widgets_values_named.facefix_megapixels, 1.25);
        const denoise = file.includes("Portrait") ? 0.50 : 0.30;
        assert.equal(canvas.widgets_values[0], denoise, file);
        assert.equal(canvas.widgets_values_named.denoise, denoise, file);
        assert.equal(canvas.widgets_values_named.grow, file.includes("SAM3") ? 4 : 2, file);
        assert.equal(canvas.widgets_values_named.feather, 4, file);
        const sampler = find("MieTelaRef2VASamplerV2");
        assert.equal(sampler.widgets_values_named.sampler, "pika_6", file);
        assert.equal(sampler.widgets_values_named.steps, 6, file);
        assert.equal(sampler.widgets_values_named.denoise, 1, file);
        assert.equal(sampler.widgets_values_named.audio_mode, "none");
        assert.equal(source(source(sampler, "references"), "canvas"), canvas);
        const components = source(canvas, "source");
        assert.equal(components.type, "GetVideoComponents");
        const save = find("CreateVideo");
        assert.equal(source(save, "audio", 1), components);
        for (const n of graph.nodes.filter(n => n.type === "MarkdownNote")) {
            assert.match(n.widgets_values[0], /中文[\s\S]+English/);
            assert.equal(n.widgets_values_named.text, n.widgets_values[0]);
        }
        if (file.includes("Portrait")) {
            const refs = source(sampler, "references");
            const resize = source(refs, "reference_images.ref_image_0");
            assert.equal(resize.type, "ResizeImageMaskNode");
            assert.equal(source(resize, "input").type, "LoadImage");
            assert.match(source(sampler, "prompt").widgets_values[0], /<Picture 1>/);
            for (const key of ["lock_first_frame", "lock_last_frame", "frame_pins"]) {
                assert.equal(refs.inputs.find(p => p.name === key).link, null, file);
            }
        }
        if (!file.includes("SAM3")) {
            const detect = source(canvas, "mask");
            assert.equal(detect.type, "MieTelaFaceDetection");
            assert.equal(source(detect, "source"), components);
            assert.equal(source(detect, "detector").type, "UltralyticsDetectorProvider");
            const gate = source(save, "images");
            assert.equal(gate.type, "ComfySwitchNode");
            assert.equal(source(gate, "switch", 1), detect);
            assert.equal(source(gate, "on_false"), components);
            const blend = source(gate, "on_true");
            assert.equal(source(blend, "track", 3), detect);
            assert.equal(source(blend, "images", 2), sampler);
            assert.equal(source(find("PreviewImage"), "images", 2), detect);
        } else {
            const track = source(source(source(canvas, "mask"), "mask"), "track_data");
            assert.equal(track.type, "SAM3_VideoTrack");
            assert.equal(source(track, "images"), components);
            assert.equal(source(track, "model"), source(source(track, "conditioning"), "clip", 1));
            assert.equal(source(save, "images", 2), sampler);
        }
    }
    const facefix = file === "Tela Ref2VA FaceFix V2.json";
    if (facefix || file === "Tela Ref2VA Video Canvas V2.json" || file === "Tela H3 Image Canvas V2.json") {
        const find = type => graph.nodes.find(n => n.type === type);
        const source = (dst, port, slot = 0) => {
            const link = dst.inputs.find(p => p.name === port).link;
            const edge = graph.links.find(l => l[0] === link);
            assert.equal(edge?.[2], slot, file + " " + port);
            return nodes.get(edge[1]);
        };
        const edit = find("MieTelaH3Canvas");
        assert.equal(edit.widgets_values_named.facefix, facefix);
        assert.equal(edit.widgets_values_named.denoise, facefix ? 0.30 : 0.65);
        assert.deepEqual(edit.widgets_values.slice(0, 3), [facefix ? 0.30 : 0.65, "auto", facefix]);
        if (file.includes("Ref2VA")) {
            const sampler = find("MieTelaRef2VASamplerV2");
            const video = find("CreateVideo");
            assert.equal(source(video, "images", 2), sampler);
            assert.equal(source(source(video, "audio", 1), "video"), source(edit, "source"));
            assert.equal(source(source(sampler, "references"), "canvas"), edit);
            assert.equal(source(edit, "mask").type, "ImageToMask");
            assert.equal(sampler.inputs.find(p => p.name === "samples").link, null);
            assert.equal(sampler.widgets_values_named.denoise, 1);
            if (facefix) assert.equal(sampler.widgets_values_named.sampler, "pika_6");
        } else {
            assert.equal(source(find("MieTelaImageV2"), "canvas"), edit);
        }
    }
    if (file === "Tela FastH3 Omni V2.json") {
        const sampler = graph.nodes.find(n => n.type === "MieTelaRef2VASamplerV2");
        const settings = sampler.widgets_values_named;
        assert.deepEqual([settings.sampler, settings.steps, settings.video_shift, settings.audio_shift],
                         ["euler", 8, 6, 3]);
        assert.ok(sampler.inputs.find(p => p.name === "options").link);
        assert.equal(graph.nodes.some(n => n.type === "MieTelaAddLoRA"), false);
    }
    const configTypes = {
        MieTelaIdeogramCanvasV2: "MieTelaIdeogramOptions",
        MieTelaIdeogramImageV2: "MieTelaIdeogramOptions", MieTelaImageV2: "MieTelaH3ImageOptions",
        MieTelaImageUpscalerV2: "MieTelaUpscalerOptionsV2", MieTelaVideoUpscalerV2: "MieTelaUpscalerOptionsV2",
        MieTelaViggleRemakeV2: "MieTelaViggleOptions",
    };
    const renderers = graph.nodes.filter(n => n.type in configTypes);
    if (/Ideogram|H3 Image|Viggle|Upscaler/.test(file)) assert.equal(renderers.length, 1, file);
    function sourceOptions(node) {
        const port = node.inputs.find(p => p.name === "options");
        assert.equal(port.type, "MIE_TELA_OPTIONS", file);
        const wire = graph.links.find(l => l[0] === port.link);
        assert.equal(wire[5], "MIE_TELA_OPTIONS", file);
        const source = nodes.get(wire[1]);
        assert.equal(source.outputs[wire[2]].name, "options", file);
        return source;
    }
    if (/LiteCa|Canvas|RefVSR|Spectral Speed/.test(file)) {
        const notes = graph.nodes.filter(n => n.type === "MarkdownNote");
        assert.ok(notes.length, file);
        for (const note of notes) {
            assert.match(note.widgets_values[0], /\*\*中文\*\*.*\n\n\*\*English\*\*/, file);
            assert.equal(note.widgets_values_named?.text, note.widgets_values[0], file);
        }
        const find = type => graph.nodes.find(n => n.type === type);
        if (file.includes("RefVSR")) {
            assert.ok(find("MieTelaAddLoRA").widgets_values[0].endsWith("adapter.safetensors"));
            const vsr = find("MieTelaRefVSRSettings");
            assert.ok(vsr.widgets_values[0].endsWith("upsampler.safetensors"));
            // scale, denoise, steps, then the 0.25.0 refine_sampler ("same" omits :sampler=, so Tela keeps its
            // RefVSR default, Euler).
            assert.deepEqual(vsr.widgets_values.slice(1), [2, 0.5, 2, "same"]);
            assert.equal(vsr.widgets_values_named.refine_sampler, "same");
            const encoder = find("MieTelaVideoEncodingOptions");
            if (encoder) assert.equal(sourceOptions(find("MieTelaRefVSRVideo")), encoder);
            assert.equal(sourceOptions(encoder ?? find("MieTelaRef2VASamplerV2")), vsr);
        }
        if (file.includes("LiteCa")) {
            const sampler = find("MieTelaFL2VASamplerV2");
            assert.equal(sourceOptions(sampler).widgets_values[0], "liteca");
            assert.deepEqual(sampler.widgets_values.slice(3, 5), [20, "euler"]);
        }
    }
    if (file.includes("Spectral")) {
        const notes = graph.nodes.filter(n => n.type === "MarkdownNote");
        assert.equal(notes.length, 2, file);
        for (const note of notes) {
            const text = note.widgets_values[0];
            assert.match(text, /\*\*中文\*\*.*\n\n\*\*English\*\*/, file);
            assert.deepEqual(note.widgets_values_named, { text }, file);
        }
        assert.ok(notes.some(n => n.widgets_values[0].includes("0.65@0,1.0@2")), file);
        const renderer = graph.nodes.find(n => /^MieTela(FL2VASampler|Ref2VASampler|Image)V2$/.test(n.type));
        const settings = sourceOptions(renderer);
        assert.equal(settings.type, "MieTelaSpectralSettings", file);
        assert.deepEqual(settings.widgets_values, [file.includes("Speed") ? "speed" : "on", 0.01, 0, ""], file);
        if (file.includes("Pika")) {
            assert.equal(renderer.widgets_values_named.sampler, "pika_6", file);
            assert.equal(renderer.widgets_values_named.steps, 6, file);
            assert.equal(renderer.widgets_values_named.denoise, 1, file);
            const family = file.includes("Ref2VA") ? "ref2va" : "fl2va";
            const models = graph.nodes.find(n => n.type === "MieTelaH3Models");
            assert.ok(models.title.toLowerCase().endsWith(family), file);
            assert.ok(models.widgets_values_named.checkpoint.includes("h3_" + family + "_"), file);
            const lora = graph.nodes.find(n => n.type === "MieTelaAddLoRA").widgets_values_named;
            assert.ok(lora.lora.includes("pika_h3_flex_" + family + "_"), file);
            assert.equal(lora.strength, 1, file);
            const window = graph.nodes.find(n => n.type === "MieTelaWindowSettings").widgets_values_named;
            assert.equal(window.force_single_pass, false, file);
            assert.equal(window.window_frames, 0, file);
            assert.equal(sourceOptions(settings).type, "MieTelaPreviewSettings", file);
            assert.equal(graph.nodes.find(n => n.type === "MieTelaRuntimeSettingsV2").widgets_values_named.attention_mode, "spark", file);
        } else {
            assert.match(renderer.widgets_values_named.prompt, /blue.*teapot/i, file);
        }
    }
    for (const node of renderers) {
        const direct = sourceOptions(node);
        const config = file.includes("Spectral") ? sourceOptions(direct) : direct;
        assert.equal(config.type, configTypes[node.type], file);
        const upstream = sourceOptions(config);
        if (node.type === "MieTelaImageV2") {
            assert.equal(upstream.type, "MieTelaPreviewSettings", file);
            assert.deepEqual(upstream.widgets_values, [true, 1, 512, 1, 12, "Latent2RGB"], file);
            assert.equal(sourceOptions(upstream).type, "MieTelaRuntimeSettingsV2", file);
        } else {
            assert.equal(upstream.type, "MieTelaRuntimeSettingsV2", file);
        }
        const values = config.widgets_values_named;
        const video = node.type === "MieTelaVideoUpscalerV2" || node.type === "MieTelaViggleRemakeV2";
        assert.ok(graph.links.some(([, from,, to]) => from === node.id &&
            nodes.get(to).type === (video ? "SaveVideo" : "SaveImage")), file);
        if (node.type.endsWith("UpscalerV2")) {
            assert.ok(values.upscaler.includes("/" + values.family + "/"), file);
            assert.equal(values.scale, "Custom");
            assert.equal(values["scale.value"], 2);
            assert.equal(values.seed, "default");
            assert.deepEqual(config.widgets_values, Object.values(values));
            if (values.family === "RelayVSR") assert.equal(values["family.detail.value"], 1);
            else assert.equal(values["family.batch"], "auto");
        } else if (node.type === "MieTelaIdeogramImageV2") {
            assert.equal(node.widgets_values_named.steps, 12);
            assert.equal(node.widgets_values_named.size_mode, file.includes("Edit") ? "match first picture" : "custom");
            assert.ok("width" in node.widgets_values_named && "height" in node.widgets_values_named);
            assert.deepEqual(node.widgets_values, Object.values(node.widgets_values_named));
        } else if (video) {
            assert.ok(values.checkpoint.includes("_" + values.task_type + "_"), file);
            const named = node.widgets_values_named;
            assert.equal(named.size_mode, "Megapixels", file);
            assert.deepEqual(node.widgets_values, [named.prompt, "", 22, 42, "fixed", "Megapixels", 0.5, 960, 544, 0], file);
            assert.deepEqual(node.widgets_values, Object.values(named));
            assert.equal(Object.keys(named).at(-1), "guide_megapixels", file);
        }
    }
    const canvas = graph.nodes.find(n => n.type === "EmptyMiniMaxH3LatentAV");
    if (isCrush) {
        assert.deepEqual(canvas.widgets_values, [736, 1312, 73]);
        assert.ok(canvas.inputs.every(input => input.link == null));
        const find = type => graph.nodes.find(n => n.type === type);
        const sampler = find("MieTelaRef2VASamplerV2");
        assert.deepEqual(sampler.widgets_values.slice(1, 3), [1489, "fixed"]);
        const refs = find("MieTelaRef2VAReferences");
        const guide = find("LoadVideo");
        const split = find("GetVideoComponents");
        function checkWire(node, name, from, slot) {
            const id = node.inputs.find(p => p.name === name).link;
            assert.deepEqual(graph.links.find(l => l[0] === id).slice(1, 3), [from.id, slot]);
        }
        checkWire(refs, "reference_video", guide, 0);
        checkWire(refs, "source_audio", split, 1);
        checkWire(split, "video", guide, 0);
        checkWire(refs, "reference_images.ref_image_0", find("ResizeImageMaskNode"), 0);
        assert.equal(find("CreateVideo").widgets_values[0], 24);
    } else if (canvas) {
        const source = (node, name, slot) => {
            const input = node.inputs.find(p => p.name === name);
            const edge = graph.links.find(l => l[0] === input?.link);
            assert.equal(edge?.[2], slot, file + " " + node.type + "." + name);
            return nodes.get(edge[1]);
        };
        const resolution = source(canvas, "width", 0);
        assert.equal(resolution.type, "ResolutionSelector", file);
        assert.equal(source(canvas, "height", 1), resolution, file);
        const portrait = resolution.widgets_values[0] === "9:16 (Portrait Widescreen)";
        const bakery = file === "Tela Latent Continuation Comparison.json";
        const [w, h] = bakery ? [672, 384] : portrait ? [544, 960] : [960, 544];
        // The sound of a latent tail lines up with the join when its source has 39 + 51 n frames.
        const [seconds, length] = file === "Tela Extend Latent V2.json" ? [5.8, 141] : [5, 124];
        assert.deepEqual(resolution.widgets_values, [portrait ? "9:16 (Portrait Widescreen)" : "16:9 (Widescreen)", bakery ? 0.25 : 0.5, 32], file);
        if (bakery) {
            // Share only A. Each C must take the AV latent from its own B.
            const control = nodes.get(7);
            assert.deepEqual(control.widgets_values, ["audio_video", "off", 0.25, 39]);
            for (const [seg, ext, prev, anchor, slot] of [[21, 92, 11, 11, 2], [31, 102, 21, 92, 3]]) {
                const s = nodes.get(seg), e = nodes.get(ext), settings = sourceOptions(e);
                assert.equal(source(s, "previous", 2), nodes.get(prev));
                assert.equal(source(settings, "source", slot), nodes.get(anchor));
                assert.deepEqual(settings.widgets_values, ["tail", 39, 0, true, false]);
                assert.equal(source(s, "history_frames", 3), control);
                assert.equal(source(settings, "frames", 3), control);
                for (const key of ["model", "prompt", "samples"]) assert.equal(source(s, key, 0), source(e, key, 0));
                for (const key of ["seed", "sampler", "steps", "video_shift", "audio_shift", "denoise"])
                    assert.equal(s.widgets_values_named[key], e.widgets_values_named[key], key);
            }
            assert.equal(source(nodes.get(52), "vae", 0), source(nodes.get(112), "vae", 0));
            assert.equal(graph.nodes.filter(n => n.type === "SaveVideo").length, 2);
        }
        assert.deepEqual(canvas.widgets_values, [w, h, length], file);
        const frames = source(canvas, "length", 1);
        assert.equal(frames.type, "ComfyMathExpression", file);
        assert.equal(frames.widgets_values[0], "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17", file);
        const duration = source(frames, "values.a", 0);
        assert.equal(duration.type, "PrimitiveFloat", file);
        assert.deepEqual(duration.widgets_values, [seconds], file);
        for (const node of graph.nodes) {
            if (node.type === "CreateVideo") assert.equal(node.widgets_values[0], 24, file);
            if (node.type === "ImageScale") {
                assert.equal(source(node, "width", 0), resolution, file);
                assert.equal(source(node, "height", 1), resolution, file);
            }
            if (node.type === "MiniMaxH3LatentUpscaleWithModel") {
                for (const [slot, dim] of ["width", "height"].entries()) {
                    const scale = source(node, dim, 1);
                    assert.equal(scale.type, "ComfyMathExpression", file);
                    assert.equal(scale.widgets_values[0], "a * 2", file);
                    assert.equal(source(scale, "values.a", slot), resolution, file);
                }
                assert.deepEqual(node.widgets_values, [2 * w, 2 * h], file);
            }
        }
    }
    if (file === "Tela Extend V2.json") {
        // Widget order of the settings node, and the node is the last link of the options chain into the sampler.
        const settings = graph.nodes.find(n => n.type === "MieTelaExtendSettings");
        assert.deepEqual(Object.keys(settings.widgets_values_named),
                         ["anchor", "frames", "at", "include_audio", "soft"], file);
        assert.deepEqual(settings.widgets_values, Object.values(settings.widgets_values_named), file);
        assert.deepEqual(settings.widgets_values, ["tail", 39, 0, true, false], file);
        assert.equal(sourceOptions(graph.nodes.find(n => n.type === "MieTelaFL2VASamplerV2")), settings, file);
        assert.equal(sourceOptions(settings).type, "MieTelaPreviewSettings", file);
        const port = name => settings.inputs.find(p => p.name === name);
        assert.equal(nodes.get(graph.links.find(l => l[0] === port("source").link)[1]).type, "LoadVideo", file);
        assert.equal(port("audio").link, null, file);
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" &&
            /中文[\s\S]+at = 0[\s\S]+English[\s\S]+at = 0/.test(n.widgets_values[0])), file);
    }
    if (file === "Tela Extend Latent V2.json") {
        // B continues from the AV Latent of A. One integer sets the locked frames and the frames that the join trims.
        const source = (node, name, slot) => {
            const edge = graph.links.find(l => l[0] === node.inputs.find(p => p.name === name).link);
            assert.equal(edge[2], slot, file + " " + name);
            return nodes.get(edge[1]);
        };
        const settings = graph.nodes.find(n => n.type === "MieTelaExtendSettings");
        const join = graph.nodes.find(n => n.type === "MieTelaJoinH3Segments");
        const a = source(join, "images_a", 2), b = source(join, "images_b", 2);
        assert.deepEqual([source(join, "audio_a", 1), source(join, "audio_b", 1)], [a, b], file);
        assert.equal(source(settings, "source", 3), a, file);
        assert.equal(sourceOptions(b), settings, file);
        assert.equal(sourceOptions(a), sourceOptions(settings), file);
        for (const name of ["model", "samples"]) assert.equal(source(a, name, 0), source(b, name, 0), file);
        const overlap = source(settings, "frames", 0);
        assert.equal(source(join, "overlap_frames", 0), overlap, file);
        assert.equal(overlap.widgets_values[0], 39, file);
        assert.deepEqual(settings.widgets_values, ["tail", 39, 0, true, false], file);
        assert.deepEqual(settings.widgets_values, Object.values(settings.widgets_values_named), file);
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" &&
            /中文[\s\S]+at = 0[\s\S]+English[\s\S]+at = 0/.test(n.widgets_values[0])), file);
    }
    for (const [id, from, output, to, input] of graph.links) {
        assert(nodes.get(from)?.outputs[output].links?.includes(id), file + " source link " + id);
        assert.equal(nodes.get(to)?.inputs[input].link, id, file + " target link " + id);
        links++;
    }
    extension.beforeConfigureGraph(graph);
    for (const node of graph.nodes) {
        if (node.type === "MieTelaAddLoRA") {
            const mode = node.widgets_values[0].includes("fl2v_turbo") ? "branch" : "auto";
            assert.equal(node.widgets_values[2], mode, file);
            assert.equal(node.widgets_values_named.apply_mode, mode, file);
        }
        if (node.type === "MieTelaRuntimeSettingsV2") {
            assert.deepEqual(node.widgets_values, Object.values(node.widgets_values_named), file);
            if (file === "Tela MAGI-2 Video.json") {
                const values = node.widgets_values_named;
                assert.deepEqual(node.widgets_values.slice(0, 4), ["Custom", 11, "GB", "spark"]);
                assert.equal(values.ram_budget, "Custom");
                assert.equal(values["ram_budget.amount"], 56);
                assert.equal(values["ram_budget.unit"], "GB");
                assert.equal(values.residency_policy, "Automatic");
                assert.equal(values.gpu_device, "Follow ComfyUI");
                const render = graph.nodes.find(n => n.type === "MieTelaMagi2Video");
                const preview = graph.nodes.find(n => n.type === "MieTelaPreviewSettings");
                const source = n => graph.links.find(l => l[0] === n.inputs.find(i => i.name === "options").link)?.[1];
                assert.equal(source(render), preview.id);
                assert.equal(source(preview), node.id);
                assert.equal(source(node), graph.nodes.find(n => n.type === "MieTelaMagi2Options").id);
                assert.equal(preview.widgets_values_named.live_preview, false);
                assert.deepEqual(render.widgets_values, Object.values(render.widgets_values_named));
                assert.deepEqual(render.widgets_values.slice(1, 7), ["540p", "16:9", "25", 2, "euler", 16]);
                assert.equal(JSON.parse(render.widgets_values[0]).global_layer.video_metadata.duration, 2);
                continue;
            }
            const policy = /FaceFix (YOLO|SAM3|Portrait) V2/.test(file) ? "Release After Run" : "Automatic";
            assert.deepEqual(node.widgets_values.slice(-5), [policy, "default", "auto", "default", "auto"], file);
            assert.ok(!("custom_vram_budget" in node.widgets_values_named));
            if (node.widgets_values[0] === "Custom") assert.deepEqual(node.widgets_values.slice(1,3), [7230,"MB"]);
        }
    }
    if (file === "Tela Ref2VA Picture Settings V2.json") {
        // Three controls per picture follow Video Audio, Persona Pack and the lock times.
        const refs = graph.nodes.find(n => n.type === "MieTelaRef2VAReferencesV2"), saved = refs.widgets_values_named;
        assert.deepEqual(Object.keys(saved).slice(4), Array.from({ length: 9 }, (_, i) =>
            [`size_mode_${i}`, `megapixels_${i}`, `prompt_only_${i}`]).flat(), file);
        assert.deepEqual(refs.widgets_values, Object.values(saved), file);
        assert.deepEqual(refs.widgets_values.slice(4, 13), ["max", 1, false, "custom", 0.5, false, "auto", 1, true], file);
        const pictures = refs.inputs.filter(p => /ref_image_/.test(p.name) && p.link != null);
        assert.deepEqual(pictures.map(p => nodes.get(graph.links.find(l => l[0] === p.link)[1]).type),
                         ["LoadImage", "LoadImage", "LoadImage"], file);
        const prompt = graph.nodes.find(n => n.type === "PrimitiveStringMultiline").widgets_values[0];
        assert.deepEqual(prompt.match(/<Picture \d>/g), ["<Picture 1>", "<Picture 2>", "<Picture 3>"], file);
        const sampler = graph.nodes.find(n => n.type === "MieTelaRef2VASamplerV2");
        assert.deepEqual(sampler.widgets_values, Object.values(sampler.widgets_values_named), file);
        assert.equal(sampler.inputs.find(p => p.name === "samples").link, null, file);
        assert.deepEqual(["width", "height", "length"].map(name => sampler.widgets_values_named[name]), [960, 544, 124], file);
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" &&
            /中文[\s\S]+Prompt Only[\s\S]+English[\s\S]+Prompt Only/.test(n.widgets_values[0])), file);
    }
    if (file === "Tela Guidance Settings V2.json") {
        const guidance = graph.nodes.find(n => n.type === "MieTelaGuidanceSettings");
        assert.deepEqual(guidance.widgets_values, Object.values(guidance.widgets_values_named));
        assert.ok(guidance.widgets_values_named.cfg > 1);
        assert.equal(graph.nodes.some(n => n.type === "MieTelaWindowSettings"), false);
        assert.equal(graph.nodes.some(n => n.type === "MieTelaAddLoRA"), false);
    }
    if (file.startsWith("Tela FL2VA Sampler") || file.startsWith("Tela FL2VA Preview and VRAM Budget")) {
        const lora = graph.nodes.find(n => n.type === "MieTelaAddLoRA");
        assert.match(lora.widgets_values[0], /pika_h3_flex_fl2va_v1_bf16\.safetensors$/, file);
        assert.equal(lora.widgets_values_named.lora, lora.widgets_values[0], file);
        const v2 = file.includes("V2");
        const sampler = graph.nodes.find(n => n.type === (v2 ? "MieTelaFL2VASamplerV2" : "MieTelaFL2VASampler"));
        const {sampler: preset, steps, denoise, video_shift} = sampler.widgets_values_named;
        assert.deepEqual([preset, steps, denoise, video_shift], ["pika_6", 6, 1, 12], file);
        const indices = v2 ? [4, 3, 6, 7] : [5, 6, 7, 11];
        assert.deepEqual(indices.map(i => sampler.widgets_values[i]), [preset, steps, denoise, video_shift], file);
    }
    if (file === "Tela ControlNet V2.json") {
        // Widget order of the settings node, and the node is the last link of the options chain into the sampler.
        const settings = graph.nodes.find(n => n.type === "MieTelaControlNetSettings");
        assert.deepEqual(Object.keys(settings.widgets_values_named), ["model", "strength", "start", "end"], file);
        assert.deepEqual(settings.widgets_values, Object.values(settings.widgets_values_named), file);
        assert.deepEqual(settings.widgets_values.slice(1), [1, 0, 1], file);
        assert.match(settings.widgets_values_named.model, /controlnet.*\.safetensors$/, file);
        assert.equal(sourceOptions(graph.nodes.find(n => n.type === "MieTelaFL2VASamplerV2")), settings, file);
        assert.equal(sourceOptions(settings).type, "MieTelaPreviewSettings", file);
        const control = settings.inputs.find(p => p.name === "control");
        assert.equal(nodes.get(graph.links.find(l => l[0] === control.link)[1]).type, "LoadVideo", file);
        // Single pass only: the example keeps the window controls at their off values.
        const window = graph.nodes.find(n => n.type === "MieTelaWindowSettings").widgets_values_named;
        assert.deepEqual([window.force_single_pass, window.window_frames], [false, 0], file);
        assert.ok(graph.nodes.some(n => n.type === "MarkdownNote" &&
            /中文[\s\S]+model_patches[\s\S]+English[\s\S]+model_patches/.test(n.widgets_values[0])), file);
    }
    if (file === "Tela Pika Native Upscale V2.json" || file === "Tela Native Upscale V2.json") {
        const pika = file.includes("Pika");
        const native = graph.nodes.find(n => n.type === "MieTelaNativeUpscaleSettings");
        assert.deepEqual(native.widgets_values, Object.values(native.widgets_values_named));
        assert.equal(native.widgets_values_named.mode, "M+N");
        assert.equal(native.widgets_values_named.low_res_steps, pika ? 4 : 3);
        assert.equal(native.widgets_values_named.high_res_steps, pika ? 2 : 1);
        // The v0.5.26 controls are saved at their defaults, after the seven original values.
        assert.equal(native.widgets_values_named.refine_steps, 0);
        assert.equal(native.widgets_values_named.refine_sampler, "same");
        assert.equal(native.widgets_values.length, 9);
        assert.equal(native.widgets_values[7], 0);
        assert.equal(native.widgets_values[8], "same");
        assert.equal(graph.nodes.find(n => n.type === "MieTelaFL2VASamplerV2").widgets_values_named.sampler, pika ? "pika_6" : "euler");
    }
    if (file === "Tela Color Match and H3 Soft.json") {
        const source = (type, input) => {
            const target = graph.nodes.find(n => n.type === type);
            const wire = target.inputs.find(i => i.name === input).link;
            const [, from, slot] = graph.links.find(([id]) => id === wire);
            return [nodes.get(from).type, slot];
        };
        assert.deepEqual(source("MieTelaColorMatch", "images"), ["GetVideoComponents", 0]);
        assert.deepEqual(source("MieTelaH3Soft", "images"), ["MieTelaColorMatch", 0]);
        assert.deepEqual(source("CreateVideo", "images"), ["MieTelaH3Soft", 0]);
        assert.deepEqual(source("CreateVideo", "audio"), ["GetVideoComponents", 1]);
        assert.deepEqual(source("CreateVideo", "fps"), ["GetVideoComponents", 2]);
    }
    const imageReference = ["Tela H3 Image Edit.json", "Tela H3 Image Reference.json"].includes(file);
    for (const image of graph.nodes.filter(node => node.type === "MieTelaH3ImageOptions")) {
        const render = graph.nodes.find(n => n.type === "MieTelaImageV2");
        const {sampler, width, height, steps} = render.widgets_values_named;
        assert.deepEqual([sampler, width, height, steps], ["lcm", 2048, 2048, 0], file);
        assert.equal(render.widgets_values.at(-1), sampler, file);
        assert.equal(graph.nodes.find(n => n.type === "MieTelaRuntimeSettingsV2").widgets_values_named.vram_budget, "8gb");
        const expected = imageReference || file === "Tela H3 Image Canvas V2.json"
            ? "MiniMax-H3\\minimax_h3_video_vae_int8_convrot.safetensors" : "auto";
        assert.equal(image.widgets_values[3], expected);
        assert.equal(image.widgets_values_named.video_vae, expected);
    }
    if (imageReference) {
        const edit = graph.nodes.find(n => n.type === "MieTelaImageV2");
        const original = edit.inputs.find(i => i.name === "reference_images.ref_image_0");
        const connection = graph.links.find(([id]) => id === original.link);
        const resize = nodes.get(connection[1]);
        assert.equal(resize.type, "ResizeImageMaskNode");
        const originalLink = graph.links.find(([id]) => id === resize.inputs[0].link);
        assert.equal(nodes.get(originalLink[1]).type, "LoadImage");
        const sourceFile = file === "Tela H3 Image Edit.json" ? "Tela H3 Image Spectral V2.json" : "Tela H3 Image.json";
        const generator = JSON.parse(read("../example_workflows/" + sourceFile));
        const prefix = generator.nodes.find(n => n.type === "SaveImage").widgets_values_named.filename_prefix;
        assert.equal(nodes.get(originalLink[1]).widgets_values_named.image, prefix.split("/").at(-1) + "_00001_.png", file);
        assert.equal(connection[2], 0);
        assert.match(edit.widgets_values[0], /<Picture 1>/);
        assert.equal(edit.widgets_values_named.prompt, edit.widgets_values[0]);
        assert(graph.links.some(([, from,, to]) => from === edit.id && nodes.get(to).type === "SaveImage"));
    }
    const once = JSON.stringify(graph);
    extension.beforeConfigureGraph(graph);
    assert.equal(JSON.stringify(graph), once, "Repeated migration changed " + file);
    for (const node of graph.nodes) {
        if (!["MieTelaFL2VASampler", "MieTelaRef2VASampler"].includes(node.type)) continue;
        const values = node.widgets_values;
        assert(["input latent", "empty latent"].includes(values[4]), file);
        assert.match(values[10], /^(auto|\d+gb)$/, file);
        assert.equal(typeof values[11], "number", file);
        assert.equal(typeof values[12], "string", file);
        samplers++;
    }
}
assert(graphs.length && samplers);
const widgets = ["text_encoder", "image_vae", "video_vae"].map(name => ({
    name, value: "dir\\model.safetensors", options: {values: ["dir/model.safetensors"]},
}));
app.graph = { _nodes: [{type: "MieTelaImage", widgets}] };
extension.afterConfigureGraph();
for (const widget of widgets) assert.equal(widget.value, widget.options.values[0]);
for (const [type, name] of [["MieTelaNativeUpscaleSettings", "upscale_model"], ["MieTelaControlNetSettings", "model"]]) {
    const widget = {name, value: "dir\\model.safetensors", options: {values: ["dir/model.safetensors"]}};
    app.graph = { _nodes: [{type, widgets: [widget]}] };
    extension.afterConfigureGraph();
    assert.equal(widget.value, "dir/model.safetensors", type);
}

// The original three widgets stay in place. Only extra_loras persists the dynamic rows.
const lookups = [];
const infoApi = { fetchApi: url => new Promise(resolve => lookups.push({url, resolve})) };
runInNewContext(read("../js/lora_rows.js").replace(/^import .*;$/gm, ""), { app, api: infoApi });
class LoRANode {
    inputs = [];
    size = [320, 120];
    widgets = [
        { name: "lora", value: "none", options: { values: ["none", "a", "dir/b", "c"] } },
        { name: "strength", value: 1, options: { min: -10, max: 10 } },
        { name: "apply_mode", value: "auto", options: { values: ["auto", "ref", "branch", "fold"] } },
        { name: "extra_loras", value: "[]" },
    ];
    addWidget(type, name, value, callback, options) {
        const w = { type, name, value, callback, options };
        this.widgets.push(w);
        return w;
    }
    removeWidget(w) { this.widgets.splice(this.widgets.indexOf(w), 1); }
    computeSize() { return [320, this.widgets.filter(w => !w.hidden).length * 24]; }
    setSize(size) { this.size = size; }
    setDirtyCanvas() {}
    get(name) { return this.widgets.find(w => w.name === name); }
    edit(name, value) {
        const w = this.get(name);
        w.value = value;
        w.callback?.(value);
    }
}
extension.beforeRegisterNodeDef(LoRANode, { name: "MieTelaAddLoRA" });
const loader = new LoRANode();
loader.onNodeCreated();
assert.deepEqual(loader.widgets.filter(w => !w.hidden).map(w => w.name), ["lora"]);
loader.edit("lora", "a");
loader.edit("lora_2", "dir/b");
loader.edit("strength_2", -10);
loader.edit("apply_mode_2", "ref");
loader.edit("lora_3", "c");
loader.edit("strength_3", 0);
assert.equal(loader.get("lora_4").value, "none");
assert.equal(loader.get("strength_4").hidden, true);
assert.equal(loader.widgets.filter(w => w.serialize !== false).length, 4);
const saved = loader.get("extra_loras").value;
loader.edit("lora_2", "none");
assert.equal(loader.get("strength_2").value, 0);
assert.equal(loader.get("lora_2").value, "c");
assert.equal(loader.get("lora_4"), undefined);
loader.edit("extra_loras", saved); // API import
assert.equal(loader.get("strength_2").value, -10);
loader.edit("lora", "none");
assert.equal(loader.get("apply_mode").value, "ref");
assert.equal(loader.get("lora").value, "dir/b");
loader.get("lora").value = "a";
loader.get("extra_loras").value = JSON.stringify([{ lora: "dir\\b", strength: 0.4 }]);
loader.onConfigure(); // workflow reload across platforms
assert.equal(loader.get("lora_2").value, "dir/b");
// The front end refreshes the first list only. The other rows must follow, also inside a subgraph.
{
    const values = ["none", "a", "dir/b", "c", "new"];
    const before = loader.get("extra_loras").value;
    loader.get("lora").options.values = values;
    app.graph = { _nodes: [{ type: "PreviewImage" }, { subgraph: { _nodes: [loader] } }] };
    extension.refreshComboInNodes();
    assert.deepEqual(["lora_2", "lora_3"].map(name => loader.get(name).options.values), [values, values]);
    assert.equal(loader.get("lora_2").value, "dir/b");
    assert.equal(loader.get("extra_loras").value, before);
}
loader.inputs.push({ name: "strength", link: 0 });
loader.edit("lora", "none");
assert.equal(loader.get("strength_2").value, 0.4);
assert.equal(loader.get("lora").value, "none");
class RefModNode extends LoRANode {
    addCustomWidget(widget) { this.widgets.push(widget); }
    widgets = [
        { name: "refmod", value: "none", options: { values: ["none", "a", "b", "c"] } },
        { name: "strength", value: 1, options: { min: 0, max: 1 } },
        { name: "copies", value: 1, options: { min: 1, max: 10 } },
        { name: "extra_refmods", value: "[]" },
    ];
}
// Avoid inheriting the mock LoRA extension registration.
RefModNode.prototype.onNodeCreated = undefined;
extension.beforeRegisterNodeDef(RefModNode, { name: "MieTelaRefModOptions" });
const mods = new RefModNode();
mods.onNodeCreated();
mods.edit("refmod", "a");
mods.edit("refmod_2", "b");
mods.edit("refmod_3", "c");
mods.edit("copies_3", 4);
mods.edit("strength_3", 0.6);
mods.edit("refmod_2", "none");
assert.deepEqual(JSON.parse(mods.get("extra_refmods").value), [{ refmod: "c", strength: 0.6, copies: 4 }]);
mods.onConfigure();
assert.equal(mods.get("copies_2").value, 4);
assert.equal(mods.get("refmod_3").value, "none");
assert.equal(mods.get("refmod_4"), undefined);
const summaryText = () => {
    const fields = [];
    const w = mods.get("refmod_summary");
    assert.equal(w.serialize, false);
    assert.equal(mods.widgets.at(-1), w);
    w.draw({ save(){}, restore(){}, translate(){}, fillRect(){}, fillText(t){ fields.push(t); } }, mods, 320, 0);
    return fields;
};
const reply = async (request, data) => {
    request.resolve({ok: true, json: async () => data});
    await new Promise(resolve => setImmediate(resolve));
};
const cat = {image: 1, audio: 1, video: 0};
await reply(lookups.at(-2), cat);
await reply(lookups.at(-1), {image: 0, audio: 0, video: 1});
await reply(lookups[0], {image: 99, audio: 0, video: 0}); // late response before restore
assert.deepEqual(summaryText().slice(-4), ["Total", 1, 1, 1]); // copies=4 does not change file contents
mods.edit("refmod_2", "none");
assert.deepEqual(summaryText(), ["Picture × 1", "Audio × 1", "Video × 0"]);
mods.edit("refmod", "dir/a & b");
assert(lookups.at(-1).url.endsWith("file=dir%2Fa%20%26%20b"));
await reply(lookups.at(-1), null);
assert.deepEqual(summaryText(), ["Unavailable"]);
mods.inputs = [{name:"refmod", link:4}];
mods.onConnectionsChange(1);
assert.deepEqual(summaryText(), ["Linked input"]);
mods.inputs = [];
mods.edit("refmod", "none");
assert.equal(mods.get("refmod_summary"), undefined);
assert.equal(mods.get("extra_refmods").value, "[]");
{
    let pins;
    runInNewContext(read("../js/viggle_pins.js").replace(/^import .*;$/gm, ""),
                    { app: { registerExtension(ext) { pins = ext; } } });
    class ViggleNode extends LoRANode {
        widgets = [{ name: "pins", value: "" }, { name: "knots", value: "" }];
    }
    ViggleNode.prototype.onNodeCreated = undefined;
    pins.beforeRegisterNodeDef(ViggleNode, { name: "MieTelaViggleOptions" });
    const node = new ViggleNode();
    node.onNodeCreated();
    const shown = () => node.widgets.filter(w => !w.hidden).map(w => [w.name, w.value]);
    assert.deepEqual(shown(), [["Picture Count", 0]]);
    node.edit("pins", "0,none,24"); // API import
    assert.deepEqual(shown(), [["Picture Count", 3], ["Pin Picture 1", true], ["Frame 1", 0], ["Pin Picture 2", false],
                               ["Pin Picture 3", true], ["Frame 3", 24]]);
    node.edit("Frame 3", 40);
    assert.equal(node.get("pins").value, "0,none,40");
    node.edit("knots", "1,0.5,0");
    assert.equal(node.get("knots").hidden, false);
    node.edit("knots", ""); // An emptied field stays until the workflow is loaded again.
    assert.equal(node.get("knots").hidden, false);
    const long = Array(150).fill("none").join(",");
    node.edit("pins", long);
    assert.deepEqual(shown(), [["pins", long]]);
    node.edit("pins", "7"); // typed into the text field
    assert.deepEqual(shown(), [["pins", "7"]]);
    node.onConfigure();
    assert.deepEqual(shown(), [["Picture Count", 1], ["Pin Picture 1", true], ["Frame 1", 7]]);
}
const ref = JSON.parse(read("../example_workflows/Tela Ref2VA Sampler V2.json"));
const adapters = ref.nodes.filter(n => n.type === "MieTelaAddLoRA");
assert.equal(adapters.length, 1);
assert.deepEqual(adapters[0].widgets_values, Object.values(adapters[0].widgets_values_named));
assert.equal(JSON.parse(adapters[0].widgets_values[3])[0].strength, 0.4);
console.log("OK", graphs.length, "workflows,", links, "links,", samplers, "V1 samplers");
