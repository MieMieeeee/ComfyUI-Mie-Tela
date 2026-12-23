import { app } from "../../scripts/app.js";

const targets = new Set(["MieTelaImageV2", "MieTelaFL2VASamplerV2", "MieTelaRef2VASamplerV2"]);
const references = new Set(["MieTelaFL2VAReferences", "MieTelaRef2VAReferencesV2"]);

function update(node) {
    const refSlot = node.inputs?.findIndex(p => p.name === "references") ?? -1;
    const refs = refSlot < 0 ? null : node.getInputNode(refSlot);
    const connected = (n, name) => n?.inputs?.some(p => p.name === name && p.link != null);
    const inherited = connected(node, "samples") || connected(node, "canvas") || connected(refs, "canvas");
    for (const widget of node.widgets ?? []) {
        if (["width", "height", "length"].includes(widget.name)) {
            widget.disabled = Boolean(inherited);
        }
    }
    node.setDirtyCanvas(true);
}

// Keep links and serialized values intact, including values restored by older graphs.
app.registerExtension({
    name: "Mie.Tela.CanvasGeometry",
    beforeRegisterNodeDef(type, data) {
        if (!targets.has(data.name) && !references.has(data.name)) return;
        const queued = new WeakSet();
        const schedule = (node) => {
            if (queued.has(node)) return;
            queued.add(node);
            requestAnimationFrame(() => {
                queued.delete(node);
                if (!node.graph) return;
                if (targets.has(node.type)) update(node);
                else for (const dest of node.getOutputNodes(0) ?? []) {
                    if (targets.has(dest.type)) update(dest);
                }
            });
        };
        for (const key of ["onConnectionsChange", "onConfigure"]) {
            const previous = type.prototype[key];
            type.prototype[key] = function (...args) {
                const result = previous?.apply(this, args);
                schedule(this);
                return result;
            };
        }
    },
    afterConfigureGraph() {
        for (const node of app.graph._nodes) {
            if (targets.has(node.type)) update(node);
        }
    },
});
