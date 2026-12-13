// Run with node tests/test_workflows.mjs. ComfyUI supplies app/api in the browser.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { runInNewContext } from "node:vm";

const read = path => readFileSync(new URL(path, import.meta.url), "utf8");
let extension;
const app = { registerExtension(ext) { extension = ext; } };
runInNewContext(read("../js/sampler_steps.js").replace(/^import .*;$/gm, ""), { app, api: {} });
const graphs = readdirSync(new URL("../example_workflows/", import.meta.url)).filter(s => s.endsWith(".json"));
let samplers = 0, links = 0;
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
    const nodes = new Map(graph.nodes.map(node => [node.id, node]));
    assert.equal(nodes.size, graph.nodes.length, file);
    for (const [id, from, output, to, input] of graph.links) {
        assert(nodes.get(from)?.outputs[output].links?.includes(id), file + " source link " + id);
        assert.equal(nodes.get(to)?.inputs[input].link, id, file + " target link " + id);
        links++;
    }
    extension.beforeConfigureGraph(graph);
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
    for (const image of graph.nodes.filter(node => node.type === "MieTelaImage")) {
        const expected = file === "Tela H3 Image Edit.json"
            ? "MiniMax-H3\\minimax_h3_video_vae_int8_convrot.safetensors" : "auto";
        assert.equal(image.widgets_values[3], expected);
        assert.equal(image.widgets_values_named.video_vae, expected);
    }
    if (file === "Tela H3 Image Edit.json") {
        const edit = graph.nodes.find(n => n.type === "MieTelaImage");
        const original = edit.inputs.find(i => i.name === "reference_images.ref_image_0");
        const connection = graph.links.find(([id]) => id === original.link);
        assert.equal(nodes.get(connection[1]).type, "LoadImage");
        assert.equal(connection[2], 0);
        assert.match(edit.widgets_values[4], /<Picture 1>/);
        assert.equal(edit.widgets_values_named.prompt, edit.widgets_values[4]);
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
console.log("OK", graphs.length, "workflows,", links, "links,", samplers, "V1 samplers");
