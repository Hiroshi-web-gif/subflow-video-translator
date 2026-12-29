(() => {
  "use strict";

  const state = {
    project: null,
    mode: "hybrid",
    roi: { x1: 0.04, y1: 0.72, x2: 0.96, y2: 0.98 },
    roiVisible: false,
    dirty: false,
    pollTimer: null,
    activeSegId: null,
    capabilities: null,
  };

  const el = (id) => document.getElementById(id);

  const refs = {
    videoFileInput: el("videoFileInput"),
    videoUrlInput: el("videoUrlInput"),
    importUrlBtn: el("importUrlBtn"),
    uploadProgressWrap: el("uploadProgressWrap"),
    uploadProgressLabel: el("uploadProgressLabel"),
    uploadProgressPct: el("uploadProgressPct"),
    uploadProgressFill: el("uploadProgressFill"),
    demoBtn: el("demoBtn"),
    demoBtnHero: el("demoBtnHero"),
    dropzone: el("dropzone"),
    emptyStage: el("emptyStage"),
    activeStage: el("activeStage"),
    recentProjects: el("recentProjects"),
    recentList: el("recentList"),
    projectMeta: el("projectMeta"),
    metaFilename: el("metaFilename"),
    metaDetails: el("metaDetails"),
    videoViewport: el("videoViewport"),
    videoPlayer: el("videoPlayer"),
    roiOverlay: el("roiOverlay"),
    roiBox: el("roiBox"),
    roiLabel: el("roiLabel"),
    roiCoordsText: el("roiCoordsText"),
    toggleRoiBtn: el("toggleRoiBtn"),
    liveSubPrimary: el("liveSubPrimary"),
    liveSubSecondary: el("liveSubSecondary"),
    playPauseBtn: el("playPauseBtn"),
    playIcon: el("playIcon"),
    stepBackBtn: el("stepBackBtn"),
    stepFwdBtn: el("stepFwdBtn"),
    currentTimeReadout: el("currentTimeReadout"),
    totalTimeReadout: el("totalTimeReadout"),
    previewModeSelect: el("previewModeSelect"),
    timelineTrack: el("timelineTrack"),
    timelineSegments: el("timelineSegments"),
    timelinePlayhead: el("timelinePlayhead"),
    segmentCount: el("segmentCount"),
    detectedLangTag: el("detectedLangTag"),
    shiftMsInput: el("shiftMsInput"),
    applyShiftBtn: el("applyShiftBtn"),
    addSegmentBtn: el("addSegmentBtn"),
    retranslateAllBtn: el("retranslateAllBtn"),
    saveSegmentsBtn: el("saveSegmentsBtn"),
    aiContextBanner: el("aiContextBanner"),
    subtitleList: el("subtitleList"),
    sourceLangSelect: el("sourceLangSelect"),
    targetLangSelect: el("targetLangSelect"),
    speechEngineSelect: el("speechEngineSelect"),
    vocalEnhanceCheck: el("vocalEnhanceCheck"),
    visualAnalysisCheck: el("visualAnalysisCheck"),
    whisperModelSelect: el("whisperModelSelect"),
    translatorSelect: el("translatorSelect"),
    geminiConfigField: el("geminiConfigField"),
    geminiApiKeyInput: el("geminiApiKeyInput"),
    ollamaConfigField: el("ollamaConfigField"),
    ollamaModelInput: el("ollamaModelInput"),
    ocrFpsInput: el("ocrFpsInput"),
    ocrEngineSelect: el("ocrEngineSelect"),
    glossaryInput: el("glossaryInput"),
    processBtn: el("processBtn"),
    progressBox: el("progressBox"),
    progressStage: el("progressStage"),
    progressPct: el("progressPct"),
    progressFill: el("progressFill"),
    progressMsg: el("progressMsg"),
    errorBox: el("errorBox"),
    visionPromptInput: el("visionPromptInput"),
    analyzeProjectVisionBtn: el("analyzeProjectVisionBtn"),
    visionMediaInput: el("visionMediaInput"),
    visionReportBox: el("visionReportBox"),
    exportToggleBtn: el("exportToggleBtn"),
    exportVariantSelect: el("exportVariantSelect"),
    opaqueBoxCheck: el("opaqueBoxCheck"),
    exportCard: el("exportCard"),
    burnVideoBtn: el("burnVideoBtn"),
    downloadBurnedLink: el("downloadBurnedLink"),
    defaultFontName: el("defaultFontName"),
    toast: el("toast"),
  };

  function showToast(msg, ms = 2800) {
    refs.toast.textContent = msg;
    refs.toast.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => {
      refs.toast.hidden = true;
    }, ms);
  }

  function showError(msg) {
    if (!msg) {
      refs.errorBox.hidden = true;
      refs.errorBox.textContent = "";
      return;
    }
    refs.errorBox.textContent = msg;
    refs.errorBox.hidden = false;
  }

  function formatTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const totalMs = Math.round(s * 1000);
    const h = Math.floor(totalMs / 3600000);
    const m = Math.floor((totalMs % 3600000) / 60000);
    const sc = Math.floor((totalMs % 60000) / 1000);
    const ms = totalMs % 1000;
    if (h > 0) {
      return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(sc).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
    }
    return `${String(m).padStart(2, "0")}:${String(sc).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
  }

  function parseTimeInput(raw) {
    const str = String(raw || "").trim().replace(",", ".");
    if (!str) return 0;
    const parts = str.split(":");
    if (parts.length === 3) {
      return Math.max(0, Number(parts[0]) * 3600 + Number(parts[1]) * 60 + Number(parts[2]));
    }
    if (parts.length === 2) {
      return Math.max(0, Number(parts[0]) * 60 + Number(parts[1]));
    }
    const n = Number(str);
    return Number.isFinite(n) ? Math.max(0, n) : 0;
  }

  function parseGlossary(raw) {
    const out = {};
    String(raw || "")
      .split(/\r?\n/)
      .forEach((line) => {
        const idx = line.indexOf("=>") >= 0 ? line.indexOf("=>") : line.indexOf("=");
        if (idx > 0) {
          const sepLen = line.slice(idx, idx + 2) === "=>" ? 2 : 1;
          const k = line.slice(0, idx).trim();
          const v = line.slice(idx + sepLen).trim();
          if (k && v) out[k] = v;
        }
      });
    return out;
  }

  function setDirty(isDirty) {
    state.dirty = isDirty;
    refs.saveSegmentsBtn.disabled = !state.project || !isDirty;
  }

  function syncRoiOverlayBounds() {
    if (!refs.videoViewport || !refs.roiOverlay) return;
    const vw = refs.videoPlayer.videoWidth || (state.project && state.project.width) || 16;
    const vh = refs.videoPlayer.videoHeight || (state.project && state.project.height) || 9;
    const cw = refs.videoViewport.clientWidth;
    const ch = refs.videoViewport.clientHeight;
    if (!cw || !ch || !vw || !vh) return;

    const scale = Math.min(cw / vw, ch / vh);
    const rw = vw * scale;
    const rh = vh * scale;
    const ox = (cw - rw) / 2;
    const oy = (ch - rh) / 2;

    refs.roiOverlay.style.inset = "auto";
    refs.roiOverlay.style.left = `${ox}px`;
    refs.roiOverlay.style.top = `${oy}px`;
    refs.roiOverlay.style.width = `${rw}px`;
    refs.roiOverlay.style.height = `${rh}px`;
  }

  function updateRoiVisual() {
    syncRoiOverlayBounds();
    const { x1, y1, x2, y2 } = state.roi;
    refs.roiBox.style.left = `${x1 * 100}%`;
    refs.roiBox.style.top = `${y1 * 100}%`;
    refs.roiBox.style.width = `${(x2 - x1) * 100}%`;
    refs.roiBox.style.height = `${(y2 - y1) * 100}%`;
    const txt = `${x1.toFixed(2)}, ${y1.toFixed(2)} – ${x2.toFixed(2)}, ${y2.toFixed(2)}`;
    refs.roiCoordsText.textContent = txt;
    refs.roiLabel.textContent = `ROI ${y1.toFixed(2)}–${y2.toFixed(2)}`;
  }

  function setRoiVisible(visible) {
    state.roiVisible = visible;
    refs.roiOverlay.hidden = !visible;
    refs.toggleRoiBtn.textContent = visible ? "ซ่อนกรอบ OCR" : "กรอบ OCR";
    if (visible) updateRoiVisual();
  }

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll("#modeSegmented .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
    if (mode === "ocr" && state.project) {
      setRoiVisible(true);
    }
    syncTranslatorFields();
  }

  function syncTranslatorFields() {
    const val = refs.translatorSelect.value || "";
    const spVal = (refs.speechEngineSelect && refs.speechEngineSelect.value) || "";
    const visOn = Boolean(refs.visualAnalysisCheck && refs.visualAnalysisCheck.checked);
    const needsGem =
      visOn ||
      val.startsWith("gemini-") ||
      (state.mode !== "ocr" && (spVal === "whisper+gemini" || spVal === "gemini-audio"));
    if (refs.geminiConfigField) {
      refs.geminiConfigField.hidden = !needsGem;
    }
    if (refs.ollamaConfigField) {
      refs.ollamaConfigField.hidden = val !== "ollama";
    }
  }

  function populateCapabilities(caps) {
    state.capabilities = caps;
    const langs = caps.languages || [];
    refs.sourceLangSelect.innerHTML = langs
      .map((l) => `<option value="${l.code}">${l.label}</option>`)
      .join("");
    refs.targetLangSelect.innerHTML = langs
      .filter((l) => l.code !== "auto")
      .map((l) => `<option value="${l.code}" ${l.code === "th" ? "selected" : ""}>${l.label}</option>`)
      .join("");
    refs.defaultFontName.textContent = caps.default_thai_font || "Noto Sans Thai";

    if (caps.gemini && caps.gemini.available && refs.geminiApiKeyInput) {
      refs.geminiApiKeyInput.placeholder = "✅ เชื่อมต่อ GEMINI_API_KEY ในระบบแล้ว (หรือวางคีย์อื่นทับได้)";
    }
    if (caps.ollama && caps.ollama.available && caps.ollama.models.length > 0) {
      refs.ollamaModelInput.value = caps.ollama.models[0];
    }
    syncTranslatorFields();
  }

  async function loadRecentProjects() {
    try {
      const res = await fetch("/api/projects");
      const list = await res.json();
      if (!Array.isArray(list) || list.length === 0) {
        refs.recentProjects.hidden = true;
        return;
      }
      refs.recentProjects.hidden = false;
      refs.recentList.innerHTML = "";
      list.slice(0, 6).forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "recent-item";
        btn.innerHTML = `<strong>${escapeHtml(item.video_filename)}</strong><span class="mono">${formatTime(item.duration)} · ${item.segment_count} บรรทัด · ${item.detected_lang || "auto"}</span>`;
        btn.addEventListener("click", () => openProject(item.project_id));
        refs.recentList.appendChild(btn);
      });
    } catch (_) {
      /* ignore */
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function updateExportAvailability() {
    const hasSegs = Boolean(state.project && state.project.segments && state.project.segments.length > 0);
    refs.exportToggleBtn.disabled = !hasSegs;
    refs.burnVideoBtn.disabled = !hasSegs;
    refs.retranslateAllBtn.disabled = !hasSegs;
    document.querySelectorAll(".export-btn").forEach((b) => {
      b.disabled = !hasSegs;
    });
    if (state.project && state.project.burned_video_path) {
      refs.downloadBurnedLink.href = `/api/projects/${state.project.project_id}/burned-video?t=${Date.now()}`;
      refs.downloadBurnedLink.hidden = false;
    } else {
      refs.downloadBurnedLink.hidden = true;
    }
  }

  function renderTimeline() {
    const proj = state.project;
    if (!proj || !proj.duration) {
      refs.timelineSegments.innerHTML = "";
      return;
    }
    const dur = proj.duration;
    refs.timelineSegments.innerHTML = proj.segments
      .map((seg) => {
        const left = Math.max(0, Math.min(100, (seg.start / dur) * 100));
        const width = Math.max(0.4, Math.min(100 - left, ((seg.end - seg.start) / dur) * 100));
        const cls = seg.source === "ocr" ? "tl-seg ocr" : "tl-seg";
        const act = seg.id === state.activeSegId ? " active" : "";
        return `<div class="${cls}${act}" data-id="${seg.id}" style="left:${left}%;width:${width}%;" title="${formatTime(seg.start)} - ${formatTime(seg.end)}: ${escapeHtml(seg.translated_text || seg.text)}"></div>`;
      })
      .join("");
  }

  function ratingBadgeHtml(vis) {
    if (!vis) return "";
    const r = vis.content_rating || "normal";
    const icon = r === "nsfw" ? "🔞" : r === "suggestive" ? "🟡" : r === "violence" ? "🟠" : "🟢";
    const label = vis.rating_label_th || r.toUpperCase();
    return `<span class="rating-badge ${escapeHtml(r)}">${icon} ${escapeHtml(label)}</span>`;
  }

  function renderVisionReport(vis, headingName = "") {
    if (!refs.visionReportBox) return;
    if (!vis) {
      refs.visionReportBox.hidden = true;
      refs.visionReportBox.innerHTML = "";
      return;
    }
    const rows = [];
    const titlePrefix = headingName ? `<strong>${escapeHtml(headingName)}</strong> · ` : "";
    rows.push(
      `<div>${titlePrefix}${ratingBadgeHtml(vis)} ${
        vis.model_used ? `<span class="mono">(${escapeHtml(vis.model_used)})</span>` : ""
      }</div>`
    );
    if (vis.scene_summary) {
      rows.push(`<p><strong>🖼️ สรุปเนื้อหาภาพ/ฉาก:</strong> ${escapeHtml(vis.scene_summary)}</p>`);
    }
    if (vis.characters) {
      rows.push(`<p><strong>👤 ตัวละคร/บุคคล:</strong> ${escapeHtml(vis.characters)}</p>`);
    }
    if (vis.pronoun_and_tone_guide) {
      rows.push(`<p><strong>🗣️ สรรพนามและโทนซับไทย:</strong> ${escapeHtml(vis.pronoun_and_tone_guide)}</p>`);
    }
    if (vis.on_screen_text) {
      rows.push(`<p><strong>🔤 ข้อความในภาพ:</strong> ${escapeHtml(vis.on_screen_text)}</p>`);
    }
    if (Array.isArray(vis.safety_tags) && vis.safety_tags.length > 0) {
      rows.push(`<p><strong>🏷️ แท็ก:</strong> <span class="mono">${escapeHtml(vis.safety_tags.join(", "))}</span></p>`);
    }
    if (Array.isArray(vis.timeline_scenes) && vis.timeline_scenes.length > 0) {
      const items = vis.timeline_scenes
        .map(
          (c) =>
            `<li><span class="mono">[${escapeHtml(c.time_label || "00:00")} · ${escapeHtml(c.rating || "normal")}]</span> ${escapeHtml(c.description)}</li>`
        )
        .join("");
      rows.push(`<div><strong>⏱️ ลำดับภาพตามเวลา:</strong><ul class="vision-timeline">${items}</ul></div>`);
    }
    refs.visionReportBox.innerHTML = rows.join("");
    refs.visionReportBox.hidden = false;
  }

  function renderAiContextBanner(proj) {
    if (!refs.aiContextBanner) return;
    if (
      !proj ||
      (!proj.speech_model_used && !proj.translator_model_used && !proj.vision_model_used && !proj.story_summary && !proj.visual_analysis)
    ) {
      refs.aiContextBanner.hidden = true;
      refs.aiContextBanner.innerHTML = "";
      return;
    }
    const parts = [];
    if (proj.visual_analysis) {
      parts.push(ratingBadgeHtml(proj.visual_analysis));
    }
    if (proj.vision_model_used) {
      parts.push(`<span>👁️ วิเคราะห์ภาพ: <strong>${escapeHtml(proj.vision_model_used)}</strong></span>`);
    }
    if (proj.speech_model_used) {
      parts.push(`<span>🎙️ จับเสียง: <strong>${escapeHtml(proj.speech_model_used)}</strong></span>`);
    }
    if (proj.translator_model_used) {
      parts.push(`<span>🤖 แปล/เกลา: <strong>${escapeHtml(proj.translator_model_used)}</strong></span>`);
    }
    if (proj.story_summary) {
      parts.push(`<span>🧠 บริบทคลิป: ${escapeHtml(proj.story_summary)}</span>`);
    }
    refs.aiContextBanner.innerHTML = parts.join("");
    refs.aiContextBanner.hidden = parts.length === 0;
  }

  function renderSegments() {
    const proj = state.project;
    const segs = proj ? proj.segments : [];
    refs.segmentCount.textContent = `${segs.length} บรรทัด`;
    renderAiContextBanner(proj);

    if (proj && proj.detected_lang) {
      refs.detectedLangTag.textContent = `${proj.detected_lang.toUpperCase()} → ${(proj.target_lang || "th").toUpperCase()}`;
      refs.detectedLangTag.hidden = false;
    } else {
      refs.detectedLangTag.hidden = true;
    }

    if (!segs.length) {
      refs.subtitleList.innerHTML = `<div class="empty-list">ยังไม่มีข้อมูลซับไตเติล — เลือกโหมดและกด <strong>“เริ่มจับเวลาและแปลเป็นไทย”</strong> ทางขวา</div>`;
      renderTimeline();
      updateExportAvailability();
      return;
    }

    refs.subtitleList.innerHTML = "";
    segs.forEach((seg, idx) => {
      const row = document.createElement("div");
      row.className = "sub-row" + (seg.id === state.activeSegId ? " active" : "");
      row.dataset.id = String(seg.id);

      const badgeLabel = seg.source === "ocr" ? "OCR ภาพ" : seg.source === "manual" ? "กำหนดเอง" : "เสียงพูด";
      const badgeCls = seg.source === "ocr" ? "src-badge ocr" : "src-badge";

      row.innerHTML = `
        <div class="sub-time-col">
          <div class="sub-row-head">
            <span class="seg-num mono">#${seg.id}</span>
            <span class="${badgeCls}">${badgeLabel}</span>
            <button type="button" class="play-cue-btn" data-act="seek" title="เล่นช่วงนี้">▶ เล่น</button>
          </div>
          <div class="time-pair">
            <input type="text" class="mono start-input" value="${formatTime(seg.start)}" aria-label="เวลาเริ่มต้น" />
            <button type="button" class="nudge-btn" data-act="start-minus" title="-0.1s">-0.1</button>
            <button type="button" class="nudge-btn" data-act="start-plus" title="+0.1s">+0.1</button>
            <button type="button" class="nudge-btn" data-act="start-now" title="จับเวลาปัจจุบันจากวิดีโอ">◎</button>
          </div>
          <div class="time-pair">
            <input type="text" class="mono end-input" value="${formatTime(seg.end)}" aria-label="เวลาสิ้นสุด" />
            <button type="button" class="nudge-btn" data-act="end-minus" title="-0.1s">-0.1</button>
            <button type="button" class="nudge-btn" data-act="end-plus" title="+0.1s">+0.1</button>
            <button type="button" class="nudge-btn" data-act="end-now" title="จับเวลาปัจจุบันจากวิดีโอ">◎</button>
          </div>
        </div>
        <div class="sub-text-col">
          <textarea class="thai-input" rows="2" placeholder="คำแปลภาษาไทย...">${escapeHtml(seg.translated_text)}</textarea>
          <textarea class="orig-input" rows="1" placeholder="ข้อความต้นฉบับ...">${escapeHtml(seg.text)}</textarea>
        </div>
        <div class="sub-actions-col">
          <button type="button" class="mini-btn" data-act="retrans">แปลใหม่</button>
          <button type="button" class="mini-btn" data-act="split">แบ่งครึ่ง</button>
          ${idx < segs.length - 1 ? `<button type="button" class="mini-btn" data-act="merge">รวมล่าง</button>` : ""}
          <button type="button" class="mini-btn danger" data-act="delete">ลบ</button>
        </div>
      `;

      const startIn = row.querySelector(".start-input");
      const endIn = row.querySelector(".end-input");
      const thIn = row.querySelector(".thai-input");
      const origIn = row.querySelector(".orig-input");

      startIn.addEventListener("change", () => {
        seg.start = parseTimeInput(startIn.value);
        startIn.value = formatTime(seg.start);
        setDirty(true);
        renderTimeline();
      });
      endIn.addEventListener("change", () => {
        seg.end = Math.max(seg.start + 0.1, parseTimeInput(endIn.value));
        endIn.value = formatTime(seg.end);
        setDirty(true);
        renderTimeline();
      });
      thIn.addEventListener("input", () => {
        seg.translated_text = thIn.value;
        setDirty(true);
        updateLiveOverlay();
      });
      origIn.addEventListener("input", () => {
        seg.text = origIn.value;
        setDirty(true);
        updateLiveOverlay();
      });

      row.addEventListener("click", (ev) => {
        const btn = ev.target.closest("button[data-act]");
        if (!btn) return;
        const act = btn.dataset.act;
        if (act === "seek") {
          refs.videoPlayer.currentTime = seg.start;
          refs.videoPlayer.play().catch(() => {});
        } else if (act === "start-minus") {
          seg.start = Math.max(0, +(seg.start - 0.1).toFixed(3));
          startIn.value = formatTime(seg.start);
          setDirty(true);
          renderTimeline();
        } else if (act === "start-plus") {
          seg.start = Math.min(Math.max(0, seg.end - 0.1), +(seg.start + 0.1).toFixed(3));
          startIn.value = formatTime(seg.start);
          setDirty(true);
          renderTimeline();
        } else if (act === "start-now") {
          seg.start = +refs.videoPlayer.currentTime.toFixed(3);
          startIn.value = formatTime(seg.start);
          setDirty(true);
          renderTimeline();
        } else if (act === "end-minus") {
          seg.end = Math.max(seg.start + 0.1, +(seg.end - 0.1).toFixed(3));
          endIn.value = formatTime(seg.end);
          setDirty(true);
          renderTimeline();
        } else if (act === "end-plus") {
          seg.end = +(seg.end + 0.1).toFixed(3);
          endIn.value = formatTime(seg.end);
          setDirty(true);
          renderTimeline();
        } else if (act === "end-now") {
          seg.end = Math.max(seg.start + 0.1, +refs.videoPlayer.currentTime.toFixed(3));
          endIn.value = formatTime(seg.end);
          setDirty(true);
          renderTimeline();
        } else if (act === "delete") {
          state.project.segments.splice(idx, 1);
          setDirty(true);
          renderSegments();
        } else if (act === "split") {
          const splitAtWord = (txt) => {
            const s = String(txt || "").trim();
            if (s.length <= 2) return [s, s];
            const mid = Math.floor(s.length / 2);
            let best = -1;
            let bestDist = Infinity;
            for (let i = Math.floor(s.length * 0.25); i <= Math.ceil(s.length * 0.75); i++) {
              if (s[i] === " " && Math.abs(i - mid) < bestDist) {
                best = i;
                bestDist = Math.abs(i - mid);
              }
            }
            const cut = best >= 0 ? best : mid;
            const left = s.slice(0, cut).trim() || s;
            const right = s.slice(cut).trim() || s;
            return [left, right];
          };
          const midT = +((seg.start + seg.end) / 2).toFixed(3);
          const [oLeft, oRight] = splitAtWord(seg.text);
          const [tLeft, tRight] = splitAtWord(seg.translated_text);
          const second = {
            ...seg,
            id: state.project.segments.length + 1,
            start: midT,
            end: seg.end,
            text: oRight,
            translated_text: tRight,
            words: [],
          };
          seg.end = Math.max(seg.start + 0.1, +(midT - 0.02).toFixed(3));
          seg.text = oLeft;
          seg.translated_text = tLeft;
          state.project.segments.splice(idx + 1, 0, second);
          renumberSegments();
          setDirty(true);
          renderSegments();
        } else if (act === "merge" && idx < segs.length - 1) {
          const next = segs[idx + 1];
          seg.end = next.end;
          seg.text = `${seg.text} ${next.text}`.trim();
          seg.translated_text = `${seg.translated_text} ${next.translated_text}`.trim();
          state.project.segments.splice(idx + 1, 1);
          renumberSegments();
          setDirty(true);
          renderSegments();
        } else if (act === "retrans") {
          retranslateSingle(seg.id);
        }
      });

      refs.subtitleList.appendChild(row);
    });

    renderTimeline();
    updateExportAvailability();
    updateLiveOverlay();
  }

  function renumberSegments() {
    if (!state.project) return;
    state.project.segments.forEach((s, i) => {
      s.id = i + 1;
    });
  }

  function applyProject(proj) {
    state.project = proj;
    if (proj.options) {
      if (proj.options.roi) {
        state.roi = { ...proj.options.roi };
        updateRoiVisual();
      }
      if (refs.opaqueBoxCheck) {
        refs.opaqueBoxCheck.checked = Boolean(proj.options.opaque_box);
      }
      if (proj.options.source_lang && refs.sourceLangSelect.options.length > 0) {
        refs.sourceLangSelect.value = proj.options.source_lang;
      }
      if (proj.options.target_lang && refs.targetLangSelect.options.length > 0) {
        refs.targetLangSelect.value = proj.options.target_lang;
      }
      if (proj.options.speech_engine && refs.speechEngineSelect) {
        refs.speechEngineSelect.value = proj.options.speech_engine;
      }
      if (typeof proj.options.vocal_enhance === "boolean" && refs.vocalEnhanceCheck) {
        refs.vocalEnhanceCheck.checked = proj.options.vocal_enhance;
      }
      if (typeof proj.options.visual_analysis === "boolean" && refs.visualAnalysisCheck) {
        refs.visualAnalysisCheck.checked = proj.options.visual_analysis;
      }
      if (proj.options.whisper_model) {
        refs.whisperModelSelect.value = proj.options.whisper_model;
      }
      if (proj.options.translator_engine) {
        refs.translatorSelect.value = proj.options.translator_engine;
        syncTranslatorFields();
      }
      if (proj.options.ollama_model) {
        refs.ollamaModelInput.value = proj.options.ollama_model;
      }
      if (proj.options.ocr_fps) {
        refs.ocrFpsInput.value = String(proj.options.ocr_fps);
      }
      if (proj.options.ocr_engine) {
        refs.ocrEngineSelect.value = proj.options.ocr_engine;
      }
      if (proj.options.glossary && typeof proj.options.glossary === "object") {
        const lines = Object.entries(proj.options.glossary).map(([k, v]) => `${k} => ${v}`);
        refs.glossaryInput.value = lines.join("\n");
      }
      setMode(proj.options.mode || proj.mode || "hybrid");
    }

    refs.emptyStage.hidden = true;
    refs.activeStage.hidden = false;
    refs.projectMeta.hidden = false;
    refs.metaFilename.textContent = proj.video_filename;
    const audioTag = proj.has_audio ? "มีเสียง" : "ไม่มีเสียง";
    refs.metaDetails.textContent = `${proj.width}×${proj.height} · ${formatTime(proj.duration)} · ${audioTag}`;
    refs.totalTimeReadout.textContent = formatTime(proj.duration);

    const videoUrl = `/api/projects/${proj.project_id}/video`;
    if (refs.videoPlayer.getAttribute("src") !== videoUrl) {
      refs.videoPlayer.src = videoUrl;
      refs.videoPlayer.load();
    }

    refs.processBtn.disabled = false;
    if (refs.analyzeProjectVisionBtn) {
      refs.analyzeProjectVisionBtn.disabled = false;
    }
    if (proj.visual_analysis) {
      renderVisionReport(proj.visual_analysis, proj.video_filename);
    }
    setDirty(false);
    renderSegments();
    showError("");
    if (proj.height > proj.width && (!proj.segments || proj.segments.length === 0)) {
      showToast("ตรวจพบคลิปแนวตั้ง 9:16 — ปรับกรอบสแกนซับให้อัตโนมัติแล้ว", 3600);
    }
  }

  async function openProject(projectId) {
    try {
      const res = await fetch(`/api/projects/${projectId}`);
      if (!res.ok) throw new Error("ไม่พบโปรเจค");
      const proj = await res.json();
      applyProject(proj);
      checkStatusOnce();
    } catch (err) {
      showError(err.message);
    }
  }

  function setUploadProgress(visible, pct = 0, label = "กำลังอัปโหลดวิดีโอ...") {
    if (!refs.uploadProgressWrap) return;
    refs.uploadProgressWrap.hidden = !visible;
    refs.uploadProgressLabel.textContent = label;
    refs.uploadProgressPct.textContent = `${Math.round(pct)}%`;
    refs.uploadProgressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  }

  function uploadFile(file) {
    if (!file) return;
    showError("");
    setUploadProgress(true, 0, `กำลังอัปโหลด ${file.name}...`);
    const fd = new FormData();
    fd.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload", true);
    xhr.upload.addEventListener("progress", (ev) => {
      if (ev.lengthComputable) {
        const pct = (ev.loaded / ev.total) * 100;
        setUploadProgress(true, pct, `กำลังอัปโหลด ${file.name}...`);
      }
    });
    xhr.addEventListener("load", () => {
      setUploadProgress(false, 0);
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const proj = JSON.parse(xhr.responseText);
          applyProject(proj);
          if (proj.height <= proj.width) {
            showToast("อัปโหลดสำเร็จ พร้อมเริ่มจับเวลา!");
          }
        } catch (err) {
          showError("ข้อมูลตอบกลับไม่ถูกต้อง");
        }
      } else {
        let errMsg = "อัปโหลดวิดีโอไม่สำเร็จ";
        try {
          const errData = JSON.parse(xhr.responseText || "{}");
          if (errData && errData.detail) errMsg = String(errData.detail);
        } catch (_) {}
        showError(errMsg);
      }
    });
    xhr.addEventListener("error", () => {
      setUploadProgress(false, 0);
      showError("การเชื่อมต่อขาดหายระหว่างอัปโหลด");
    });
    xhr.send(fd);
  }

  async function importFromUrl() {
    const url = (refs.videoUrlInput && refs.videoUrlInput.value.trim()) || "";
    if (!url) {
      showError("กรุณาวางลิงก์วิดีโอหรือลิงก์ Google Drive ก่อน");
      return;
    }
    showError("");
    refs.importUrlBtn.disabled = true;
    setUploadProgress(true, 35, "กำลังดึงวิดีโอจากลิงก์...");
    try {
      const res = await fetch("/api/import-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "ไม่สามารถดึงวิดีโอจากลิงก์ได้");
      }
      refs.videoUrlInput.value = "";
      applyProject(data);
      if (data.height <= data.width) {
        showToast("นำเข้าวิดีโอจากลิงก์สำเร็จ พร้อมเริ่มจับเวลา!");
      }
    } catch (err) {
      showError(err.message);
    } finally {
      setUploadProgress(false, 0);
      refs.importUrlBtn.disabled = false;
    }
  }

  async function createDemoProject() {
    showError("");
    refs.demoBtn.disabled = true;
    refs.demoBtnHero.disabled = true;
    showToast("กำลังสร้างวิดีโอตัวอย่าง (เสียงพูด + ซับฝังภาพ)...", 6000);
    try {
      const res = await fetch("/api/demo", { method: "POST" });
      if (!res.ok) throw new Error("ไม่สามารถสร้างวิดีโอตัวอย่างได้");
      const proj = await res.json();
      applyProject(proj);
      showToast("โหลดวิดีโอตัวอย่างแล้ว กดเริ่มจับเวลาและแปลเป็นไทยได้เลย!");
    } catch (err) {
      showError(err.message);
    } finally {
      refs.demoBtn.disabled = false;
      refs.demoBtnHero.disabled = false;
    }
  }

  function currentOptions() {
    return {
      mode: state.mode,
      source_lang: refs.sourceLangSelect.value || "auto",
      target_lang: refs.targetLangSelect.value || "th",
      speech_engine: (refs.speechEngineSelect && refs.speechEngineSelect.value) || "whisper+gemini",
      vocal_enhance: refs.vocalEnhanceCheck ? Boolean(refs.vocalEnhanceCheck.checked) : true,
      visual_analysis: refs.visualAnalysisCheck ? Boolean(refs.visualAnalysisCheck.checked) : true,
      whisper_model: refs.whisperModelSelect.value || "auto",
      translator_engine: refs.translatorSelect.value || "gemini-auto",
      gemini_model: "auto",
      gemini_api_key: (refs.geminiApiKeyInput && refs.geminiApiKeyInput.value.trim()) || "",
      ollama_model: refs.ollamaModelInput.value.trim() || "qwen2.5:7b",
      roi: { ...state.roi },
      ocr_fps: Number(refs.ocrFpsInput.value) || 5,
      ocr_engine: refs.ocrEngineSelect.value || "auto",
      opaque_box: Boolean(refs.opaqueBoxCheck && refs.opaqueBoxCheck.checked),
      glossary: parseGlossary(refs.glossaryInput.value),
    };
  }

  async function analyzeCurrentProjectVision() {
    if (!state.project) return;
    showError("");
    if (refs.analyzeProjectVisionBtn) refs.analyzeProjectVisionBtn.disabled = true;
    showToast("👁️ กำลังวิเคราะห์เนื้อหาในภาพ/ฉาก (ปกติ & NSFW) ด้วย Gemini Vision...", 5000);
    try {
      const res = await fetch(`/api/projects/${state.project.project_id}/analyze-vision`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gemini_api_key: (refs.geminiApiKeyInput && refs.geminiApiKeyInput.value.trim()) || "",
          gemini_model: "auto",
          max_frames: 6,
          custom_prompt: (refs.visionPromptInput && refs.visionPromptInput.value.trim()) || "",
          target_lang: refs.targetLangSelect.value || "th",
        }),
      });
      const updated = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(updated.detail || "วิเคราะห์ภาพไม่สำเร็จ");
      state.project = updated;
      renderAiContextBanner(updated);
      renderVisionReport(updated.visual_analysis, updated.video_filename);
      showToast("วิเคราะห์เนื้อหาในภาพสำเร็จ!");
    } catch (err) {
      showError(err.message);
    } finally {
      if (refs.analyzeProjectVisionBtn) refs.analyzeProjectVisionBtn.disabled = false;
    }
  }

  async function analyzeUploadedVisionMedia(file) {
    if (!file) return;
    showError("");
    showToast(`👁️ กำลังวิเคราะห์ ${file.name} ด้วย Gemini Vision...`, 6000);
    if (refs.visionReportBox) {
      refs.visionReportBox.hidden = false;
      refs.visionReportBox.innerHTML = `<p>⏳ กำลังส่งภาพเข้าชุดโมเดล Gemini Vision (รองรับทั้งเนื้อหาปกติ &amp; NSFW)...</p>`;
    }
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("gemini_api_key", (refs.geminiApiKeyInput && refs.geminiApiKeyInput.value.trim()) || "");
      fd.append("gemini_model", "auto");
      fd.append("max_frames", "6");
      fd.append("custom_prompt", (refs.visionPromptInput && refs.visionPromptInput.value.trim()) || "");
      fd.append("target_lang", (refs.targetLangSelect && refs.targetLangSelect.value) || "th");
      const res = await fetch("/api/vision/analyze", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "วิเคราะห์รูปภาพ/คลิปไม่สำเร็จ");
      renderVisionReport(data, file.name);
      showToast(`วิเคราะห์ ${file.name} เสร็จสมบูรณ์!`);
    } catch (err) {
      if (refs.visionReportBox) refs.visionReportBox.hidden = true;
      showError(err.message);
    }
  }

  function renderProgress(status) {
    if (!status || status.state === "idle") {
      refs.progressBox.hidden = true;
      return;
    }
    refs.progressBox.hidden = false;
    refs.progressStage.textContent =
      status.state === "completed" ? "เสร็จสมบูรณ์" : status.state === "error" ? "ผิดพลาด" : "กำลังประมวลผล";
    refs.progressPct.textContent = `${Math.round(status.progress || 0)}%`;
    refs.progressFill.style.width = `${Math.min(100, Math.max(0, status.progress || 0))}%`;
    refs.progressMsg.textContent = status.message || "";
    if (status.state === "error" && status.error) {
      showError(status.error);
    }
  }

  async function checkStatusOnce() {
    if (!state.project) return;
    try {
      const res = await fetch(`/api/projects/${state.project.project_id}/status`);
      if (!res.ok) return;
      const st = await res.json();
      renderProgress(st);
      if (st.state === "queued" || st.state === "running") {
        startPolling();
      }
    } catch (_) {}
  }

  function startPolling() {
    stopPolling();
    refs.processBtn.disabled = true;
    refs.burnVideoBtn.disabled = true;
    state.pollTimer = setInterval(async () => {
      if (!state.project) {
        stopPolling();
        return;
      }
      try {
        const res = await fetch(`/api/projects/${state.project.project_id}/status`);
        const st = await res.json();
        renderProgress(st);
        if (st.state === "completed") {
          stopPolling();
          const projRes = await fetch(`/api/projects/${state.project.project_id}`);
          const fresh = await projRes.json();
          applyProject(fresh);
          showToast(st.message || "ประมวลผลเสร็จสมบูรณ์!");
          loadRecentProjects();
        } else if (st.state === "error") {
          stopPolling();
          refs.processBtn.disabled = false;
          updateExportAvailability();
        }
      } catch (err) {
        console.warn("Poll error:", err);
      }
    }, 900);
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function startProcessing() {
    if (!state.project) return;
    showError("");
    refs.processBtn.disabled = true;
    try {
      const res = await fetch(`/api/projects/${state.project.project_id}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(currentOptions()),
      });
      const st = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(st.detail || "ไม่สามารถเริ่มประมวลผลได้");
      renderProgress(st);
      startPolling();
    } catch (err) {
      showError(err.message);
      refs.processBtn.disabled = false;
    }
  }

  async function saveSegments(shiftMs = null) {
    if (!state.project) return;
    try {
      const res = await fetch(`/api/projects/${state.project.project_id}/segments`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          segments: state.project.segments,
          auto_sort: true,
          shift_ms: shiftMs,
        }),
      });
      const updated = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(updated.detail || "บันทึกการแก้ไขไม่สำเร็จ");
      state.project = updated;
      setDirty(false);
      renderSegments();
      showToast(shiftMs ? `เลื่อนเวลา ${shiftMs > 0 ? "+" : ""}${shiftMs}ms แล้ว` : "บันทึกซับไตเติลแล้ว");
    } catch (err) {
      showError(err.message);
    }
  }

  async function retranslateSingle(segmentId = null) {
    if (!state.project) return;
    if (state.dirty) {
      await saveSegments();
    }
    showToast(segmentId ? `กำลังแปลบรรทัด #${segmentId} ใหม่...` : "กำลังแปลใหม่ทั้งหมด...", 5000);
    try {
      const res = await fetch(`/api/projects/${state.project.project_id}/retranslate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          segment_id: segmentId,
          source_lang: refs.sourceLangSelect.value || "auto",
          target_lang: refs.targetLangSelect.value || "th",
          translator_engine: refs.translatorSelect.value || "gemini-auto",
          gemini_model: "auto",
          gemini_api_key: (refs.geminiApiKeyInput && refs.geminiApiKeyInput.value.trim()) || "",
          ollama_model: refs.ollamaModelInput.value.trim() || "qwen2.5:7b",
          glossary: parseGlossary(refs.glossaryInput.value),
        }),
      });
      const updated = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(updated.detail || "แปลใหม่ไม่สำเร็จ");
      state.project = updated;
      renderSegments();
      showToast("อัปเดตคำแปลภาษาไทยเรียบร้อย!");
    } catch (err) {
      showError(err.message);
    }
  }

  async function burnVideo() {
    if (!state.project) return;
    if (state.dirty) await saveSegments();
    showError("");
    const variant = refs.exportVariantSelect.value || "translated";
    try {
      const opaque_box = Boolean(refs.opaqueBoxCheck && refs.opaqueBoxCheck.checked);
      const res = await fetch(`/api/projects/${state.project.project_id}/burn`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ variant, opaque_box }),
      });
      const st = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(st.detail || "ไม่สามารถเริ่มฝังซับลงวิดีโอได้");
      renderProgress(st);
      startPolling();
    } catch (err) {
      showError(err.message);
    }
  }

  function updateLiveOverlay() {
    const t = refs.videoPlayer.currentTime || 0;
    refs.currentTimeReadout.textContent = formatTime(t);
    const dur = (state.project && state.project.duration) || refs.videoPlayer.duration || 1;
    refs.timelinePlayhead.style.left = `${Math.min(100, (t / dur) * 100)}%`;

    const mode = refs.previewModeSelect.value;
    const segs = (state.project && state.project.segments) || [];
    const cur = segs.find((s) => t >= s.start && t <= s.end) || null;

    if (mode === "off" || !cur) {
      refs.liveSubPrimary.textContent = "";
      refs.liveSubSecondary.textContent = "";
    } else if (mode === "original") {
      refs.liveSubPrimary.textContent = cur.text || "";
      refs.liveSubSecondary.textContent = "";
    } else if (mode === "translated") {
      refs.liveSubPrimary.textContent = cur.translated_text || cur.text || "";
      refs.liveSubSecondary.textContent = "";
    } else {
      refs.liveSubPrimary.textContent = cur.translated_text || cur.text || "";
      refs.liveSubSecondary.textContent =
        cur.translated_text && cur.text && cur.translated_text !== cur.text ? cur.text : "";
    }

    const newActive = cur ? cur.id : null;
    if (newActive !== state.activeSegId) {
      state.activeSegId = newActive;
      document.querySelectorAll(".sub-row").forEach((r) => {
        r.classList.toggle("active", Number(r.dataset.id) === newActive);
      });
      document.querySelectorAll(".tl-seg").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.id) === newActive);
      });
    }
  }

  // Interactive ROI Drag & Resize
  function initRoiDragging() {
    let dragMode = null;
    let startPt = null;
    let startRoi = null;

    refs.roiBox.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      const handle = ev.target.dataset ? ev.target.dataset.handle : null;
      dragMode = handle || "move";
      startPt = { x: ev.clientX, y: ev.clientY };
      startRoi = { ...state.roi };
      refs.roiBox.setPointerCapture(ev.pointerId);
    });

    refs.roiBox.addEventListener("pointermove", (ev) => {
      if (!dragMode || !startPt) return;
      const rect = refs.roiOverlay.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dx = (ev.clientX - startPt.x) / rect.width;
      const dy = (ev.clientY - startPt.y) / rect.height;
      let { x1, y1, x2, y2 } = startRoi;
      const minW = 0.1;
      const minH = 0.06;

      if (dragMode === "move") {
        const w = x2 - x1;
        const h = y2 - y1;
        x1 = Math.max(0, Math.min(1 - w, x1 + dx));
        y1 = Math.max(0, Math.min(1 - h, y1 + dy));
        x2 = x1 + w;
        y2 = y1 + h;
      } else {
        if (dragMode.includes("w")) x1 = Math.max(0, Math.min(x2 - minW, x1 + dx));
        if (dragMode.includes("e")) x2 = Math.min(1, Math.max(x1 + minW, x2 + dx));
        if (dragMode.includes("n")) y1 = Math.max(0, Math.min(y2 - minH, y1 + dy));
        if (dragMode.includes("s")) y2 = Math.min(1, Math.max(y1 + minH, y2 + dy));
      }
      state.roi = {
        x1: +x1.toFixed(3),
        y1: +y1.toFixed(3),
        x2: +x2.toFixed(3),
        y2: +y2.toFixed(3),
      };
      updateRoiVisual();
    });

    const endDrag = () => {
      dragMode = null;
      startPt = null;
    };
    refs.roiBox.addEventListener("pointerup", endDrag);
    refs.roiBox.addEventListener("pointercancel", endDrag);
  }

  function wireEvents() {
    refs.videoFileInput.addEventListener("change", (ev) => {
      const f = ev.target.files && ev.target.files[0];
      if (f) uploadFile(f);
      ev.target.value = "";
    });

    ["dragenter", "dragover"].forEach((evName) => {
      refs.dropzone.addEventListener(evName, (ev) => {
        ev.preventDefault();
        refs.dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evName) => {
      refs.dropzone.addEventListener(evName, (ev) => {
        ev.preventDefault();
        refs.dropzone.classList.remove("dragover");
      });
    });
    refs.dropzone.addEventListener("drop", (ev) => {
      const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
      if (f) uploadFile(f);
    });

    refs.demoBtn.addEventListener("click", createDemoProject);
    refs.demoBtnHero.addEventListener("click", createDemoProject);

    if (refs.importUrlBtn) {
      refs.importUrlBtn.addEventListener("click", importFromUrl);
    }
    if (refs.videoUrlInput) {
      refs.videoUrlInput.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          importFromUrl();
        }
      });
    }

    document.querySelectorAll("#modeSegmented .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    document.querySelectorAll(".chip-btn[data-roi]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [x1, y1, x2, y2] = btn.dataset.roi.split(",").map(Number);
        state.roi = { x1, y1, x2, y2 };
        if (state.project) setRoiVisible(true);
        else updateRoiVisual();
      });
    });

    refs.translatorSelect.addEventListener("change", syncTranslatorFields);
    if (refs.speechEngineSelect) {
      refs.speechEngineSelect.addEventListener("change", syncTranslatorFields);
    }
    if (refs.visualAnalysisCheck) {
      refs.visualAnalysisCheck.addEventListener("change", syncTranslatorFields);
    }
    if (refs.analyzeProjectVisionBtn) {
      refs.analyzeProjectVisionBtn.addEventListener("click", analyzeCurrentProjectVision);
    }
    if (refs.visionMediaInput) {
      refs.visionMediaInput.addEventListener("change", (ev) => {
        const f = ev.target.files && ev.target.files[0];
        if (f) analyzeUploadedVisionMedia(f);
        ev.target.value = "";
      });
    }

    refs.toggleRoiBtn.addEventListener("click", () => setRoiVisible(!state.roiVisible));
    refs.processBtn.addEventListener("click", startProcessing);
    refs.saveSegmentsBtn.addEventListener("click", () => saveSegments());
    refs.retranslateAllBtn.addEventListener("click", () => retranslateSingle(null));

    refs.applyShiftBtn.addEventListener("click", () => {
      const ms = Number(refs.shiftMsInput.value) || 0;
      if (ms !== 0) {
        saveSegments(ms);
        refs.shiftMsInput.value = "0";
      }
    });

    refs.addSegmentBtn.addEventListener("click", () => {
      if (!state.project) return;
      const t = +(refs.videoPlayer.currentTime || 0).toFixed(3);
      state.project.segments.push({
        id: state.project.segments.length + 1,
        start: t,
        end: +(t + 2.5).toFixed(3),
        text: "",
        translated_text: "",
        source: "manual",
        confidence: 1.0,
        detected_lang: state.project.detected_lang || "",
        words: [],
      });
      setDirty(true);
      renderSegments();
    });

    refs.playPauseBtn.addEventListener("click", () => {
      if (refs.videoPlayer.paused) refs.videoPlayer.play().catch(() => {});
      else refs.videoPlayer.pause();
    });
    refs.videoPlayer.addEventListener("play", () => {
      refs.playIcon.innerHTML = `<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>`;
    });
    refs.videoPlayer.addEventListener("pause", () => {
      refs.playIcon.innerHTML = `<polygon points="6 4 20 12 6 20 6 4"></polygon>`;
    });
    refs.videoPlayer.addEventListener("timeupdate", updateLiveOverlay);
    refs.videoPlayer.addEventListener("seeked", updateLiveOverlay);
    refs.videoPlayer.addEventListener("loadedmetadata", () => {
      if (state.roiVisible) updateRoiVisual();
      else syncRoiOverlayBounds();
    });
    window.addEventListener("resize", () => {
      if (state.roiVisible) updateRoiVisual();
      else syncRoiOverlayBounds();
    });

    refs.stepBackBtn.addEventListener("click", () => {
      refs.videoPlayer.currentTime = Math.max(0, refs.videoPlayer.currentTime - 0.5);
    });
    refs.stepFwdBtn.addEventListener("click", () => {
      refs.videoPlayer.currentTime = Math.min(
        refs.videoPlayer.duration || 99999,
        refs.videoPlayer.currentTime + 0.5
      );
    });

    refs.previewModeSelect.addEventListener("change", updateLiveOverlay);

    refs.timelineTrack.addEventListener("click", (ev) => {
      if (!state.project || !state.project.duration) return;
      const rect = refs.timelineTrack.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      refs.videoPlayer.currentTime = ratio * state.project.duration;
    });

    refs.exportToggleBtn.addEventListener("click", () => {
      refs.exportCard.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    document.querySelectorAll(".export-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!state.project) return;
        if (state.dirty) {
          await saveSegments();
        }
        const fmt = btn.dataset.format;
        const variant = refs.exportVariantSelect.value || "translated";
        const opaque = Boolean(refs.opaqueBoxCheck && refs.opaqueBoxCheck.checked);
        const url = `/api/projects/${state.project.project_id}/export?format=${fmt}&variant=${variant}&opaque_box=${opaque}`;
        const a = document.createElement("a");
        a.href = url;
        a.style.display = "none";
        document.body.appendChild(a);
        a.click();
        a.remove();
      });
    });

    refs.burnVideoBtn.addEventListener("click", burnVideo);

    // Spacebar toggles play/pause when not typing in inputs
    document.addEventListener("keydown", (ev) => {
      if (ev.code === "Space" && state.project) {
        const tag = (document.activeElement && document.activeElement.tagName) || "";
        if (["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(tag)) return;
        ev.preventDefault();
        if (refs.videoPlayer.paused) refs.videoPlayer.play().catch(() => {});
        else refs.videoPlayer.pause();
      }
    });

    initRoiDragging();
  }

  async function init() {
    wireEvents();
    updateRoiVisual();
    try {
      const res = await fetch("/api/capabilities");
      const caps = await res.json();
      populateCapabilities(caps);
    } catch (err) {
      showError("ไม่สามารถเชื่อมต่อเซิร์ฟเวอร์ได้");
    }
    loadRecentProjects();
  }

  init();
})();
