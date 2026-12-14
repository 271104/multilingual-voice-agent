// Frontend: records audio with MediaRecorder, posts it to the FastAPI backend, renders results.
// No framework on purpose: the interesting parts of this project are in the backend.

const LANGUAGES = [
  ["", "Auto-detect"],
  ["hinglish", "Hinglish"],
  ["en", "English"],
  ["hi", "Hindi"],
  ["mr", "Marathi"],
  ["ta", "Tamil"],
  ["te", "Telugu"],
  ["bn", "Bengali"],
  ["gu", "Gujarati"],
  ["kn", "Kannada"],
];

const $ = (id) => document.getElementById(id);

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".panel").forEach((p) =>
      p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`)
    );
  });
});

document.querySelectorAll(".lang-select").forEach((select) => {
  for (const [value, name] of LANGUAGES) select.add(new Option(name, value));
});

// ---------- health ----------
fetch("/api/health")
  .then((r) => r.json())
  .then((h) => {
    const flag = (name, on) => `<span class="${on ? "on" : "off"}">${name} ${on ? "✓" : "✗"}</span>`;
    $("health").innerHTML = `Whisper <b>${h.whisper_model}</b> · <span id="llm-flag">LLM …</span> · ${flag("TTS", h.tts)} · ${flag("RAG", h.rag)}`;
    return fetch("/api/llm-check").then((r) => r.json());
  })
  .then((c) => {
    if (!c) return;
    const el = $("llm-flag");
    el.className = c.ok ? "on" : "off";
    el.textContent = c.ok ? `LLM ✓ ${c.model}` : `LLM ✗ ${c.model}: ${c.error}`;
  })
  .catch(() => ($("health").textContent = "Backend not reachable"));

// ---------- recording ----------
function pickMimeType() {
  const options = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return options.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
}

// Wires a mic button: first click starts recording, second click stops and calls onAudio(blob).
function setupMic(button, onAudio, canStart = () => true) {
  let recorder = null;
  let chunks = [];
  const label = button.querySelector(".label");
  const idleText = label.textContent;

  button.addEventListener("click", async () => {
    if (button.classList.contains("busy")) return;

    if (recorder && recorder.state === "recording") {
      recorder.stop();
      return;
    }
    if (!canStart()) return;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (err) {
      alert("Microphone blocked. Open the app at http://localhost:8000 and allow mic access.");
      return;
    }
    const mimeType = pickMimeType();
    recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    chunks = [];
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop()); // release the mic (turns off the browser's red dot)
      button.classList.remove("recording");
      button.classList.add("busy");
      label.textContent = "Processing…";
      try {
        await onAudio(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }));
      } finally {
        button.classList.remove("busy");
        label.textContent = idleText;
      }
    };
    recorder.start();
    button.classList.add("recording");
    label.textContent = "Listening… tap to stop";
  });
}

async function postAudio(url, blob, fields) {
  const form = new FormData();
  const ext = blob.type.includes("ogg") ? "ogg" : blob.type.includes("mp4") ? "mp4" : "webm";
  form.append("audio", blob, `recording.${ext}`);
  for (const [k, v] of Object.entries(fields)) form.append(k, v);
  const response = await fetch(url, { method: "POST", body: form });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

// ---------- shared rendering ----------
const escapeHtml = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function timingsBar(t) {
  const stages = Object.entries(t).filter(([k]) => k !== "total");
  const known = stages.reduce((s, [, v]) => s + v, 0);
  const other = Math.max(0, t.total - known);
  const parts = [...stages, ["other", other]].filter(([, v]) => v > 0);
  return `<div class="timings">${parts
    .map(([k, v]) => `<span class="t-${k}" style="flex:${v}" title="${k}: ${v} ms">${k} ${Math.round(v)}ms</span>`)
    .join("")}</div>`;
}

function languageInfo(d) {
  const candidates = d.candidates.map((c) => `${c.language} ${(c.probability * 100).toFixed(0)}%`).join(", ");
  return `
    <dt>Language</dt><dd><b>${escapeHtml(d.language_name)}</b> <span class="badge">whisper: ${escapeHtml(d.whisper_language)}</span>
      ${d.stt_model ? `<span class="badge">model: ${escapeHtml(d.stt_model)}</span>` : ""}
      ${d.dual_decoded ? '<span class="badge warn">ambiguous → dual decode</span>' : ""}</dd>
    <dt>Candidates</dt><dd>${escapeHtml(candidates)} <span class="badge">raw top: ${escapeHtml(d.raw_top_language)}</span></dd>
    <dt>Raw transcript</dt><dd>${escapeHtml(d.transcript)}</dd>`;
}

// ---------- dictation ----------
setupMic($("d-mic"), async (blob) => {
  const details = $("d-details");
  try {
    const d = await postAudio("/api/dictate", blob, {
      target_script: $("d-script").value,
      tone: $("d-tone").value,
      language_hint: $("d-lang").value,
      previous_text: $("d-output").value,
    });
    $("d-output").value = d.output_text;

    const route = d.is_command
      ? `<span class="badge cmd">command: ${escapeHtml(d.intent)}</span>`
      : `<span class="badge">dictation · ${escapeHtml(d.polish_strategy)}</span>${
          d.trailing_command ? ` <span class="badge cmd">then command: ${escapeHtml(d.trailing_command)}</span>` : ""}`;
    const recovery = d.polish_strategy === "llm_strict" ? "fixed by strict retry" : "used safe fallback";
    const problems = [
      d.missing_entities.length && `dropped ${d.missing_entities.join(", ")}`,
      d.invented_numbers.length && `made up ${d.invented_numbers.join(", ")}`,
    ].filter(Boolean);
    const guard = problems.length
      ? `<span class="badge warn">LLM first ${escapeHtml(problems.join(" and "))} → ${recovery}</span>`
      : d.checked_facts.length
        ? `<span class="badge">kept: ${escapeHtml(d.checked_facts.join(", "))}</span>`
        : `<span class="badge">no numbers or dates to check</span>`;
    details.innerHTML = `
      <h3>What happened</h3>
      <dl class="kv">
        ${languageInfo(d)}
        <dt>Route</dt><dd>${route}</dd>
        ${d.is_command ? "" : `<dt>Fact check</dt><dd>${guard}</dd>
        ${d.llm_error ? `<dt>LLM error</dt><dd><span class="badge warn">${escapeHtml(d.llm_error)}</span></dd>` : ""}
        ${d.target_script ? `<dt>Script</dt><dd>${escapeHtml(d.target_script)} · ${(d.script_consistency * 100).toFixed(0)}% consistent</dd>` : ""}`}
        <dt>Latency</dt><dd>${d.timings_ms.total} ms total${timingsBar(d.timings_ms)}</dd>
      </dl>`;
  } catch (err) {
    details.innerHTML = `<h3>Error</h3>${escapeHtml(err.message)}`;
  }
  details.classList.remove("hidden");
});

$("d-copy").addEventListener("click", () => navigator.clipboard.writeText($("d-output").value));
$("d-clear").addEventListener("click", () => {
  $("d-output").value = "";
  $("d-details").classList.add("hidden");
});

// ---------- agent ----------
function addMessage(cls, html) {
  const el = document.createElement("div");
  el.className = `msg ${cls}`;
  el.innerHTML = html;
  $("a-log").appendChild(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

setupMic($("a-mic"), async (blob) => {
  try {
    const d = await postAudio("/api/agent", blob, { language_hint: $("a-lang").value });
    addMessage("user", `${escapeHtml(d.transcript)}<div class="src">${escapeHtml(d.language_name)}</div>`);
    addMessage("bot", `${escapeHtml(d.answer)}<div class="src">source: ${escapeHtml(d.source)}${d.tts_error ? " · voice unavailable" : ""}</div>`);
    if (d.audio_b64) new Audio(`data:${d.audio_mime};base64,${d.audio_b64}`).play();
    $("a-details").innerHTML = `<h3>Last turn</h3><dl class="kv">${languageInfo(d)}
      ${d.llm_error ? `<dt>LLM error</dt><dd><span class="badge warn">${escapeHtml(d.llm_error)}</span></dd>` : ""}
      <dt>Latency</dt><dd>${d.timings_ms.total} ms total${timingsBar(d.timings_ms)}</dd></dl>`;
    $("a-details").classList.remove("hidden");
  } catch (err) {
    addMessage("bot error", escapeHtml(err.message));
  }
});

// ---------- dataset recorder ----------
let prompts = [];
let promptIndex = 0;
let recordedIds = new Set();
let lastRecordedIndex = 0;

function showPrompt() {
  const p = prompts[promptIndex];
  if (!p) return;
  $("r-prompt").value = p.id;
  $("r-meta").textContent = `${p.id} · ${p.category} · ${p.language}${p.is_command === "1" ? " · command" : ""}`;
  $("r-say").textContent = p.spoken_text;
  $("r-expect").textContent = p.ideal_output ? `Expected output: ${p.ideal_output}` : "";
  $("r-progress").textContent = `${recordedIds.size} of ${prompts.length} recorded${recordedIds.has(p.id) ? " · this one is done ✓" : ""}`;
}

function setRecorderStatus(kind, text) {
  $("r-status").className = `status ${kind}`;
  $("r-status").textContent = text;
}

// Load this speaker's progress and jump to the first sentence they have not recorded yet.
async function loadProgress() {
  const speaker = $("r-speaker").value.trim();
  const ids = speaker ? await fetch(`/api/dataset/recorded?speaker=${encodeURIComponent(speaker)}`).then((r) => r.json()) : [];
  recordedIds = new Set(ids);
  promptIndex = Math.max(0, prompts.findIndex((p) => !recordedIds.has(p.id)));
  showPrompt();
}

// Loudest moment of the clip, 0 to 1. A muted or far-away mic stays close to 0.
async function peakLevel(blob) {
  const context = new AudioContext();
  try {
    const samples = (await context.decodeAudioData(await blob.arrayBuffer())).getChannelData(0);
    return samples.reduce((peak, s) => Math.max(peak, Math.abs(s)), 0);
  } finally {
    context.close();
  }
}
const MIN_PEAK = 0.05;

fetch("/api/prompts")
  .then((r) => r.json())
  .then((list) => {
    prompts = list;
    for (const p of prompts) $("r-prompt").add(new Option(`${p.id} (${p.category})`, p.id));
    $("r-speaker").value = localStorage.getItem("speaker") || "";
    return loadProgress();
  });

$("r-speaker").addEventListener("change", loadProgress);
$("r-redo").addEventListener("click", () => { promptIndex = lastRecordedIndex; showPrompt(); $("r-mic").click(); });

$("r-prompt").addEventListener("change", (e) => {
  promptIndex = prompts.findIndex((p) => p.id === e.target.value);
  showPrompt();
});
$("r-prev").addEventListener("click", () => { promptIndex = Math.max(0, promptIndex - 1); showPrompt(); });
$("r-next").addEventListener("click", () => { promptIndex = Math.min(prompts.length - 1, promptIndex + 1); showPrompt(); });

setupMic(
  $("r-mic"),
  async (blob) => {
    const speaker = $("r-speaker").value.trim();
    const prompt = prompts[promptIndex];
    localStorage.setItem("speaker", speaker);
    try {
      const peak = await peakLevel(blob);
      if (peak < MIN_PEAK) {
        setRecorderStatus("err", "Not saved: almost no sound. Check that the right microphone is on, then try again.");
        return;
      }
      await postAudio("/api/dataset/clip", blob, { prompt_id: prompt.id, speaker });
      recordedIds.add(prompt.id);
      lastRecordedIndex = promptIndex;
      URL.revokeObjectURL($("r-audio").src);
      $("r-audio").src = URL.createObjectURL(blob);
      $("r-last").classList.remove("hidden");
      const allDone = recordedIds.size === prompts.length;
      setRecorderStatus("ok", `Saved ${prompt.id}: "${prompt.spoken_text}"${allDone ? " · All sentences recorded!" : ""}`);
      promptIndex = Math.min(prompts.length - 1, promptIndex + 1);
      showPrompt();
    } catch (err) {
      setRecorderStatus("err", err.message);
    }
  },
  () => {
    if ($("r-speaker").value.trim()) return true;
    setRecorderStatus("err", "Enter a speaker name first.");
    $("r-speaker").focus();
    return false;
  }
);
