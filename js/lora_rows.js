import { app } from "../../scripts/app.js";

const TYPE = "MieTelaAddLoRA";
const canonical = name => name.replaceAll("\\", "/");

// Keep the original three widgets and stack socket intact. Only the extra
// rows use the optional JSON field, shared by GUI saves and API prompts.
function setupRows(node) {
    const widget = name => node.widgets.find(w => w.name === name);
    const first = { lora: widget("lora"), strength: widget("strength"), apply_mode: widget("apply_mode") };
    const data = widget("extra_loras");
    if (!data || !first.lora || !first.strength || !first.apply_mode) return;
    data.hidden = true;
    const rows = [first];
    const linked = name => node.inputs?.some(p => p.name === name && p.link != null);
    const files = () => first.lora.options.values;
    const choices = () => first.apply_mode.options.values;

    function append() {
        const i = rows.length + 1;
        const add = (kind, name, value, options) => {
            const w = node.addWidget(kind, name + "_" + i, value, () => edited(row), {
                ...options, serialize: false,
            });
            w.serialize = false;
            return w;
        };
        const row = {
            lora: add("combo", "lora", "none", { values: files() }),
            strength: add("number", "strength", 1, { ...first.strength.options }),
            apply_mode: add("combo", "apply_mode", "auto", { values: choices() }),
        };
        rows.push(row);
    }

    function fill(row, values) {
        row.lora.value = values?.lora ?? "none";
        row.strength.value = values?.strength ?? 1;
        row.apply_mode.value = values?.apply_mode ?? "auto";
    }

    function values(row) {
        return { lora: row.lora.value, strength: row.strength.value, apply_mode: row.apply_mode.value };
    }

    function refresh(shrink = false) {
        const active = row => row.lora.value !== "none" || (row === first && linked("lora"));
        if (rows.length === 2 && !active(first) && !active(rows[1])) {
            dropLast();
            shrink = true;
        }
        if (active(rows.at(-1))) append();
        for (const [i, row] of rows.entries()) {
            row.lora.label = "LoRA " + (i + 1);
            if (i) row.lora.options.values = files();
            row.strength.label = "strength " + (i + 1);
            row.apply_mode.label = "apply_mode " + (i + 1);
            row.strength.hidden = !active(row) && !(i === 0 && linked("strength"));
            row.apply_mode.hidden = !active(row) && !(i === 0 && linked("apply_mode"));
        }
        const height = node.computeSize()[1];
        node.setSize([node.size[0], shrink ? height : Math.max(node.size[1], height)]);
        node.setDirtyCanvas(true, true);
    }

    function dropLast() {
        const last = rows.pop();
        for (const w of Object.values(last)) node.removeWidget(w);
    }

    function edited(row) {
        const index = rows.indexOf(row);
        if (index < 0) return;
        const remove = row.lora.value === "none" && index < rows.length - 1 &&
            (index > 0 || !Object.keys(first).some(linked));
        if (remove) {
            for (let i = index; i + 1 < rows.length; i++) fill(rows[i], values(rows[i+1]));
            dropLast();
        }
        refresh(remove);
        data.value = JSON.stringify(rows.slice(1, -1).map(values));
    }

    const callback = first.lora.callback;
    first.lora.callback = function (...args) {
        const result = callback?.apply(this, args);
        edited(first);
        return result;
    };

    function restore() {
        let saved;
        try { saved = JSON.parse(data.value || "[]"); }
        catch { return; } // Leave invalid data for the backend to report.
        if (!Array.isArray(saved) || saved.some(r => typeof r?.lora !== "string")) return;
        const selected = saved.filter(r => r.lora !== "none");
        while (rows.length > selected.length + 1) dropLast();
        const names = new Map(selected.length ? files().map(name => [canonical(name), name]) : []);
        selected.forEach((item, i) => {
            if (!rows[i+1]) append();
            fill(rows[i+1], { ...item, lora: names.get(canonical(item.lora)) ?? item.lora });
        });
        refresh();
    }
    // API imports set each widget via its callback, bypassing onConfigure.
    const dataCallback = data.callback;
    data.callback = function (...args) {
        const result = dataCallback?.apply(this, args);
        restore();
        return result;
    };
    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        restore();
        return result;
    };
    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const result = connections?.apply(this, args);
        if (args[0] === 1) refresh();
        return result;
    };
    refresh(true);
}

app.registerExtension({
    name: "Mie.TelaLoRARows",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== TYPE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            setupRows(this);
            return result;
        };
    },
});
