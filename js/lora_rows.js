import { app } from "../../scripts/app.js";

const TYPES = new Map([
    ["MieTelaAddLoRA", ["lora", "LoRA", "apply_mode", "auto"]],
    ["MieTelaRefModOptions", ["refmod", "RefMod", "copies", 1]],
]);
const canonical = name => name.replaceAll("\\", "/");

// Preserve the original widgets and input sockets. Only the extra rows use
// the optional JSON field, shared by GUI saves and API prompts.
function setupRows(node, [file, label, control, initial]) {
    const widget = name => node.widgets.find(w => w.name === name);
    const first = { [file]: widget(file), strength: widget("strength"), [control]: widget(control) };
    const data = widget("extra_" + file + "s");
    if (!data || Object.values(first).some(w => !w)) return;
    data.hidden = true;
    const rows = [first];
    const linked = name => node.inputs?.some(p => p.name === name && p.link != null);
    const files = () => first[file].options.values;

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
            [file]: add("combo", file, "none", { values: files() }),
            strength: add("number", "strength", 1, { ...first.strength.options }),
            [control]: add(control === "copies" ? "number" : "combo", control, initial, first[control].options),
        };
        rows.push(row);
    }

    function fill(row, values) {
        row[file].value = values?.[file] ?? "none";
        row.strength.value = values?.strength ?? 1;
        row[control].value = values?.[control] ?? initial;
    }

    function values(row) {
        return { [file]: row[file].value, strength: row.strength.value, [control]: row[control].value };
    }

    function refresh(shrink = false) {
        const active = row => row[file].value !== "none" || (row === first && linked(file));
        if (rows.length === 2 && !active(first) && !active(rows[1])) {
            dropLast();
            shrink = true;
        }
        if (active(rows.at(-1))) append();
        for (const [i, row] of rows.entries()) {
            row[file].label = label + " " + (i + 1);
            if (i) row[file].options.values = files();
            row.strength.label = "strength " + (i + 1);
            row[control].label = control + " " + (i + 1);
            row.strength.hidden = !active(row) && !(i === 0 && linked("strength"));
            row[control].hidden = !active(row) && !(i === 0 && linked(control));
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
        const remove = row[file].value === "none" && index < rows.length - 1 &&
            (index > 0 || !Object.keys(first).some(linked));
        if (remove) {
            for (let i = index; i + 1 < rows.length; i++) fill(rows[i], values(rows[i+1]));
            dropLast();
        }
        refresh(remove);
        data.value = JSON.stringify(rows.slice(1, -1).map(values));
    }

    const callback = first[file].callback;
    first[file].callback = function (...args) {
        const result = callback?.apply(this, args);
        edited(first);
        return result;
    };

    function restore() {
        let saved;
        try { saved = JSON.parse(data.value || "[]"); }
        catch { return; } // Leave invalid data for the backend to report.
        if (!Array.isArray(saved) || saved.some(r => typeof r?.[file] !== "string")) return;
        const selected = saved.filter(r => r[file] !== "none");
        while (rows.length > selected.length + 1) dropLast();
        const names = new Map(selected.length ? files().map(name => [canonical(name), name]) : []);
        selected.forEach((item, i) => {
            if (!rows[i+1]) append();
            fill(rows[i+1], { ...item, [file]: names.get(canonical(item[file])) ?? item[file] });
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
        const config = TYPES.get(nodeData.name);
        if (!config) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            setupRows(this, config);
            return result;
        };
    },
});
