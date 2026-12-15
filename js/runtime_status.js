import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const stylesheet = document.createElement("link");
stylesheet.rel = "stylesheet";
stylesheet.href = new URL("./runtime_status.css", import.meta.url).href;
document.head.append(stylesheet);

function mountStatus(node) {
    if (node.telaRuntimePanel) return node.telaRuntimePanel;

    const card = document.createElement("section");
    card.className = "tela-runtime-card";
    card.dataset.state = "idle";
    card.innerHTML = `
        <strong data-role="title" role="status" aria-live="polite">Not checked</strong>
        <div class="tela-runtime-build-controls tela-local" data-role="local">
            <button type="button" data-role="archive">Import archive…</button>
            <button type="button" data-role="pick">Choose executable…</button>
            <button type="button" data-role="disconnect" hidden>Disconnect</button>
            <input type="file" data-role="file" accept=".zip,.tar.gz" hidden>
        </div>
        <progress data-role="progress" aria-label="Runtime check progress" hidden></progress>
        <p data-role="phase" hidden></p>
        <p data-role="summary" hidden></p>
        <div data-role="builds" hidden>
            <p data-role="driver"></p>
            <div class="tela-runtime-build-controls">
                <label>CUDA build <select data-role="build"></select></label>
                <button type="button" data-role="install">Install selected build</button>
            </div>
            <p data-role="buildReason" hidden></p>
        </div>
        <div data-role="download" hidden>
            <div class="tela-runtime-links">
                <a data-role="official" target="_blank" rel="noopener noreferrer">Download Tela</a>
            </div>
            <p data-role="instruction"></p>
            <code data-role="folder"></code>
        </div>`;
    const details = document.createElement("details");
    details.hidden = true;
    details.innerHTML = '<summary>Details</summary><pre data-role="details"></pre>';
    card.append(details);
    const panel = Object.fromEntries(
        Array.from(card.querySelectorAll("[data-role]"), item => [item.dataset.role, item])
    );
    panel.card = card;
    panel.diagnostic = details;
    panel.install.addEventListener("click", () => checkRuntime(node, "update", panel.build.value));
    const zh = navigator.language.startsWith("zh");
    if (zh) {
        panel.archive.textContent = "导入压缩包…";
        panel.pick.textContent = "选择本机程序…";
        panel.disconnect.textContent = "取消指定";
    }
    panel.archive.title = zh ? "选择官方 ZIP 或 TAR.GZ，校验通过后安装到 ComfyUI 服务器"
        : "Choose an official ZIP or TAR.GZ to verify and install on the ComfyUI server";
    panel.pick.title = zh ? "在服务器本机选择已解压的 bin/tela.exe 或 bin/tela"
        : "Choose bin/tela.exe or bin/tela from a trusted folder on the server desktop";
    panel.disconnect.title = zh ? "恢复自动选择，保留原文件" : "Return to automatic selection without deleting any runtime";
    panel.archive.addEventListener("click", () => panel.file.click());
    panel.file.addEventListener("change", () => {
        const file = panel.file.files[0];
        panel.file.value = "";
        if (file) checkRuntime(node, "archive", null, file);
    });
    panel.pick.addEventListener("click", () => checkRuntime(node, "pick"));
    panel.disconnect.addEventListener("click", () => checkRuntime(node, "disconnect"));
    node.telaRuntimePanel = panel;
    node.addDOMWidget("Tela runtime status", "tela-runtime-status", card, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => panel.download.hidden && panel.builds.hidden ? 155 : 265,
    });
    const [width, height] = node.computeSize();
    node.setSize([Math.max(345, width), height]);
    return panel;
}

function setState(node, state, title, details = "") {
    const panel = mountStatus(node);
    panel.card.dataset.state = state;
    panel.local.hidden = state === "checking";
    panel.title.textContent = title;
    panel.progress.hidden = state !== "checking";
    panel.phase.hidden = state !== "checking" && state !== "error";
    panel.progress.removeAttribute("value");
    panel.phase.textContent = state === "error" ? details : "";
    panel.summary.hidden = true;
    panel.details.textContent = details;
    panel.diagnostic.hidden = !details || state === "error";
    panel.diagnostic.open = false;
    panel.download.hidden = true;
    panel.builds.hidden = true;
    return panel;
}

function showResult(node, result) {
    const panel = setState(node, result.runtime_ready ? "ready" : "missing",
        result.runtime_ready ? "Runtime ready" : "Runtime unavailable", result.status);
    panel.disconnect.hidden = result.source !== "manual";
    panel.archive.hidden = Boolean(result.external);
    panel.pick.hidden = result.source === "TELA_EXECUTABLE";
    if (result.summary || (!result.runtime_ready && !result.download)) {
        panel.summary.hidden = false;
        panel.summary.textContent = result.summary ?? result.status;
        if (!result.summary) panel.diagnostic.hidden = true;
    }
    if (result.download) {
        const { official, archive, directory } = result.download;
        panel.download.hidden = false;
        panel.official.href = official;
        panel.instruction.textContent = "Import " + archive
            + " above, or place it here on the ComfyUI server and restart ComfyUI.";
        panel.folder.textContent = directory;
    }
    if (node.telaRollbackButton) {
        node.telaUpdateButton.disabled = node.telaRollbackButton.disabled = Boolean(result.external);
        const previous = [result.previous_version, result.previous_build].filter(Boolean).join(" ");
        node.telaRollbackButton.name = previous ? `Restore Tela ${previous}` : "Restore Previous Version";
    }
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

function showProgress(panel, event) {
    const messages = {
        picker: "Select bin/tela.exe or bin/tela on the ComfyUI server desktop and confirm the trusted build…",
        checksum: "Verifying archive SHA-256…",
        cuda: "Starting Tela and checking CUDA…",
        release: "Checking approved Tela versions…",
        extract: "Extracting the verified runtime…",
        verify: "Checking the executable and H3 library…",
        rollback: "Restoring the previous Tela version…",
    };
    panel.progress.removeAttribute("value");
    if (event.phase === "download" || (event.phase === "extract" && event.received != null)) {
        const mib = bytes => (bytes / (1024 * 1024)).toFixed(1);
        const activity = event.phase === "download" ? "Downloading Tela… " : "Extracting Tela… ";
        panel.phase.textContent = activity + mib(event.received) + " MiB"
            + (event.total ? " / " + mib(event.total) + " MiB" : "");
        if (event.total) {
            panel.progress.max = event.total;
            panel.progress.value = event.received;
        }
    } else {
        panel.phase.textContent = messages[event.phase] ?? "Checking runtime files on this ComfyUI server…";
    }
}

async function readEvents(response, onProgress, onActivity) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    try {
        for (;;) {
            const {value, done} = await reader.read();
            if (done) break;
            onActivity();
            pending += decoder.decode(value, {stream: true});
            const lines = pending.split("\n");
            pending = lines.pop();
            for (const line of lines) {
                if (!line.trim()) continue;
                const event = JSON.parse(line);
                if (event.event === "error") throw new Error(event.status);
                if (event.event === "result") return event;
                if (event.event === "progress") onProgress(event);
            }
        }
        throw new Error("ComfyUI closed the check without returning a result.");
    } finally {
        await reader.cancel().catch(() => {});
    }
}

async function chooseRuntimeBuild(node) {
    if (node.telaRuntimeChecking) return;
    node.telaRuntimeChecking = true;
    setState(node, "checking", "Checking CUDA builds");
    let result;
    try {
        const response = await api.fetchApi("/mie/tela/check-runtime?action=builds", {
            method: "POST", signal: AbortSignal.timeout(10000),
        });
        if (!response.ok) throw new Error(`Runtime options returned HTTP ${response.status}.`);
        result = await response.json();
    } catch (error) {
        setState(node, "error", "Could not check CUDA builds", error.message ?? String(error));
        return;
    } finally {
        node.telaRuntimeChecking = false;
        node.setDirtyCanvas(true, true);
    }
    if (result.busy) return checkRuntime(node, "status");
    if (result.external) return checkRuntime(node, "check");
    if (!result.choices.length) return setState(node, "error", "No managed builds", result.reason);
    if (result.choices.length < 2) return checkRuntime(node, "update");

    const panel = setState(node, "choice", "Update Tela");
    panel.build.replaceChildren(...result.choices.map(choice => {
        const option = new Option(`Tela ${choice.version} · ${choice.build}`, choice.build);
        option.disabled = !choice.enabled;
        return option;
    }));
    const selected = result.choices.find(choice => choice.build === result.active_build && choice.enabled)
        ?? result.choices.find(choice => choice.enabled);
    panel.build.value = selected?.build ?? "";
    panel.install.disabled = !selected;
    panel.driver.textContent = result.driver_cuda ? `NVIDIA driver supports CUDA ${result.driver_cuda}.` : "NVIDIA driver capability unavailable.";
    const reason = result.choices.find(choice => choice.reason)?.reason;
    panel.buildReason.textContent = reason ?? "";
    panel.buildReason.hidden = !reason;
    panel.builds.hidden = false;
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

async function checkRuntime(node, action = "check", build, file) {
    if (node.telaRuntimeChecking) return;
    node.telaRuntimeChecking = true;
    const controller = new AbortController();
    let timeout;
    let limit = file ? 900 : 95;
    const titles = {check: "Checking runtime", update: "Updating Tela", rollback: "Restoring Tela", status: "Checking runtime update",
        pick: "Choose a trusted Tela build", disconnect: "Restoring automatic selection", archive: "Importing local archive"};
    const phases = {check: "runtime", update: "release", rollback: "rollback", status: "runtime", pick: "picker"};
    const watch = () => {
        clearTimeout(timeout);
        timeout = setTimeout(() => controller.abort(), limit * 1000);
    };
    try {
        const panel = setState(node, "checking", titles[action]);
        showProgress(panel, {phase: phases[action]});
        if (file) panel.phase.textContent = `Uploading ${file.name} (${(file.size / 1048576).toFixed(1)} MiB)…`;
        watch();
        const query = new URLSearchParams({action});
        if (build) query.set("cuda", build);
        const url = `/mie/tela/check-runtime?${query}`;
        const options = {method: "POST", signal: controller.signal};
        if (["archive", "pick", "disconnect"].includes(action)) options.headers = {"X-Mie-Tela-Local": "1"};
        if (file) options.body = file;
        const response = await api.fetchApi(url, options);
        limit = 95;
        watch();
        if (response.status === 404) {
            throw new Error("The check endpoint is unavailable. Restart ComfyUI after updating the plugin.");
        }
        if (!response.ok) {
            const data = await response.json().catch(() => null);
            throw new Error(data?.status ?? "Unexpected response from ComfyUI (HTTP " + response.status + ").");
        }
        const result = await readEvents(response, event => showProgress(panel, event), watch);
        showResult(node, result);
    } catch (error) {
        const reason = controller.signal.aborted ? `No response from ComfyUI within ${limit} seconds.` : error.message ?? error;
        setState(node, "error", `Runtime ${action} failed`, String(reason));
    } finally {
        clearTimeout(timeout);
        node.telaRuntimeChecking = false;
        node.setDirtyCanvas(true, true);
    }
}

app.registerExtension({
    name: "Mie.TelaCheckRuntime",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MieTelaCheckRuntime") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const button = this.addWidget("button", "Check Runtime", null, () => checkRuntime(this), {serialize: false});
            button.serialize = false;
            const update = this.addWidget("button", "Update Tela", null, () => chooseRuntimeBuild(this), {serialize: false});
            update.serialize = false;
            this.telaUpdateButton = update;
            this.telaRollbackButton = this.addWidget("button", "Restore Previous Version", null,
                () => checkRuntime(this, "rollback"), {serialize: false});
            this.telaRollbackButton.serialize = false;
            mountStatus(this);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            onExecuted?.apply(this, arguments);
            if (this.telaRuntimeChecking) return;
            if (Array.isArray(output?.tela_runtime) && output.tela_runtime[0]) {
                showResult(this, output.tela_runtime[0]);
            } else if (Array.isArray(output?.text)) {
                const status = output.text.join("\n");
                showResult(this, { runtime_ready: status.startsWith("Runtime ready:"), status });
            }
        };
    },
});
