// Model, profile, and pull-job UI behavior.

export function createModelUi(context) {
  const {
    apiJson,
    getCurrentStatus,
    refreshStatusAndInstalled,
    formatSize,
    modelStorageKey,
    switchTab,
    sessionThinkManualByModel,
    thinkToggle,
    THINK_KEY,
    state,
    profReasoningBudgetField,
    profGpuLayersField,
    profFlashAttnField,
    profKvKField,
    profKvVField,
    profileEditorTitle,
    profileEditorMeta,
    profPresetInfo,
    profScopeSelect,
    resetVariantProfileBtn,
    resetModelProfileBtn,
    profSystemPrompt,
    profContextSize,
    profMaxTokens,
    profTemperature,
    profTopP,
    profTopK,
    profMinP,
    profRepeatPenalty,
    profPresencePenalty,
    profThinkSupported,
    profThinkDefault,
    profReasoningBudget,
    profGpuLayers,
    profFlashAttn,
    profKvK,
    profKvV,
    profileSaveStatus,
    useBuiltinPresetsToggle,
    profileEditorCard,
    installedList,
    modelSelect,
    aihubList,
    aihubAllToggle,
    hfInspectWrap,
    hfInspectTitle,
    hfInspectNote,
    hfVariantsTable,
    pullBanner,
    pullTitle,
    pullPct,
    pullBar,
    pullMsg,
  } = context;

  const drafterField = document.getElementById('profDrafterField');
  const drafterSelect = document.getElementById('profDrafter');
  const drafterRadioList = document.getElementById('profDrafterList');
  const profMoeModeField = document.getElementById('profMoeModeField');
  const profMoeMode = document.getElementById('profMoeMode');
  const profMoeAdvancedFields = document.getElementById('profMoeAdvancedFields');
  const findDraftersBtn = document.getElementById('findDraftersBtn');
  const getDrafterBtn = document.getElementById('getDrafterBtn');
  const drafterStatus = document.getElementById('drafterStatus');
  const drafterList = document.getElementById('drafterList');
  const libraryEmpty = document.getElementById('libraryEmpty');
  const modelFactsEl = document.getElementById('modelFacts');
  const modelUseBtn = document.getElementById('modelUseBtn');
  const modelDeleteBtn = document.getElementById('modelDeleteBtn');
  const profTemperatureSlider = document.getElementById('profTemperatureSlider');
  const serverFields = document.getElementById('profServerFields');
  const geniexFields = document.getElementById('profGeniexFields');
  const GENIEX_INPUTS = { compute: 'profCompute', powerMode: 'profPowerMode' };
  const serverLogDetails = document.getElementById('serverLogDetails');
  const serverLog = document.getElementById('serverLog');
  const SERVER_INPUTS = {
    parallel: 'profParallel', cacheRam: 'profCacheRam',
    moeCacheMib: 'profMoeCacheMib', nCpuMoe: 'profNCpuMoe', cpuShare: 'profCpuShare',
    idleSleep: 'profIdleSleep', extraOptions: 'profExtraOptions',
  };
  let installedItemById = {};
  let activeDetailTarget = null;
  let temperaturePlaceholder = 0.8;
  const compactFmt = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });

  if (profTemperatureSlider && profTemperature) {
    profTemperatureSlider.addEventListener('input', () => {
      profTemperature.value = Number(profTemperatureSlider.value).toFixed(2);
    });
    profTemperature.addEventListener('input', () => {
      const val = profTemperature.value.trim();
      const num = val === '' ? temperaturePlaceholder : Number(val);
      if (Number.isFinite(num)) profTemperatureSlider.value = String(Math.max(0, Math.min(2, num)));
    });
  }

  function renderFacts(container, entries) {
    if (!container) return;
    container.innerHTML = '';
    for (const [label, value] of entries) {
      if (!value) continue;
      const row = document.createElement('div');
      row.className = 'panel-field-row';
      const dt = document.createElement('dt');
      dt.textContent = label;
      const dd = document.createElement('dd');
      dd.textContent = String(value);
      row.append(dt, dd);
      container.appendChild(row);
    }
  }

  function syncDetailActions(target) {
    activeDetailTarget = target;
    const item = installedItemById[target];
    if (!item) return;
    const isChosen = modelSelect.value === target;
    const isLoaded = Boolean(item.isLoaded);
    if (modelUseBtn) {
      modelUseBtn.textContent = isLoaded && isChosen ? 'In use' : (isChosen ? 'Chosen' : 'Use this model');
      modelUseBtn.disabled = isChosen;
    }
    if (modelDeleteBtn) {
      modelDeleteBtn.classList.toggle('hidden', item.isExternal);
      modelDeleteBtn.textContent = item.isLinked ? `Unlink ${item.precision}` : `Delete ${item.precision}`;
    }
    const status = getCurrentStatus() || {};
    const liveParts = [];
    if (isLoaded) {
      liveParts.push(status.loadedDevice ? `Running on ${status.loadedDevice}` : 'Loaded in runtime');
      if (status.moeSplit) {
        liveParts.push(
          status.moeCacheMib > 0
            ? `experts in RAM (${(status.moeCacheMib / 1024).toFixed(1)} GB GPU cache)`
            : 'experts in RAM',
        );
      }
      if (status.loadedDrafter) {
        liveParts.push(`with drafter ${String(status.loadedDrafter).split('/').pop()}`);
      }
    }
    const statusLabel = isLoaded ? liveParts.join(', ') : (isChosen ? 'Selected for chat' : 'Installed');
    const typeLabel = [
      item.isMoe ? (item.expertCount ? `Mixture of experts (${item.expertCount} experts)` : 'Mixture of experts') : '',
      item.type ? item.type.toUpperCase() : '',
    ].filter(Boolean).join(', ');
    const summary = item.summary || {};
    renderFacts(modelFactsEl, [
      ['Status', statusLabel],
      ['File', [item.precision, item.sizeBytes ? formatSize(item.sizeBytes) : ''].filter(Boolean).join(', ')],
      ['Context', (() => { const c = item?.isLoaded ? summary.effectiveContextTokens : (item?.memoryFit?.recommendedContext || summary.effectiveContextTokens); return c ? `${Number(c).toLocaleString()} tokens` : ''; })()],
      ['Runtime', item.runtimeLabel],
      ['Type', typeLabel],
      ['Source', item.isExternal ? 'External server' : (item.isLinked ? (item.missingOnDisk ? 'Linked (missing file)' : 'Linked local GGUF') : 'Local cache')],
      ['Preset', summary.hasCustom ? 'Custom profile' : (summary.presetName || 'Runtime defaults')],
    ]);
  }

  modelUseBtn?.addEventListener('click', () => {
    if (!activeDetailTarget) return;
    modelSelect.value = activeDetailTarget;
    localStorage.setItem(modelStorageKey(), activeDetailTarget);
    applyModelThinkState(activeDetailTarget);
    syncDetailActions(activeDetailTarget);
    void refreshInstalledListSelection();
  });

  modelDeleteBtn?.addEventListener('click', async () => {
    const item = activeDetailTarget && installedItemById[activeDetailTarget];
    if (!item || item.isExternal) return;
    const promptMsg = item.isLinked
      ? `Unlink local GGUF '${activeDetailTarget}'? Source files on disk will NOT be deleted.`
      : `Delete '${activeDetailTarget}' from local model cache?`;
    if (!window.confirm(promptMsg)) return;
    try {
      await apiJson('/api/models/remove', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: activeDetailTarget, allowWholeModel: false }),
      });
      state.selectedModelTarget = null;
      state.editingProfileTarget = null;
      await refreshStatusAndInstalled();
    } catch (err) {
      window.alert(err.message);
    }
  });

  function refreshInstalledListSelection() {
    for (const btn of installedList.querySelectorAll('.panel-row')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.target === state.selectedModelTarget));
    }
  }

  async function loadServerLog() {
    try {
      const data = await apiJson('/api/server/log');
      serverLog.textContent = data.lines.length ? data.lines.join('\n') : 'Nothing yet. The log fills when a model loads.';
      serverLog.scrollTop = serverLog.scrollHeight;
    } catch (err) {
      serverLog.textContent = err.message;
    }
  }

  serverLogDetails.addEventListener('toggle', () => {
    if (serverLogDetails.open) void loadServerLog();
  });
  document.getElementById('refreshServerLogBtn').addEventListener('click', () => void loadServerLog());

  let drafters = [];
  let savedDrafter = '';
  let pickedDrafter = false;

  const DRAFTER_SOURCE = {
    model: 'Included in the model repository', reviewed: 'Compatible', declared: 'Compatible',
  };

  function drafterName(d) {
    if (d.id === 'built-in') return 'MTP, built into the model';
    if (d.id === 'ngram-simple') return 'Repeat text from the chat (no download; helps when editing text or code)';
    return `${d.method} · ${d.repo}`;
  }

  function drafterLabel(d) {
    if (!d.repo) return drafterName(d);
    const state = d.installed ? 'downloaded' : 'not downloaded';
    return `${drafterName(d)} · ${formatSize(d.sizeBytes)} · ${DRAFTER_SOURCE[d.source]} · ${state}`;
  }

  function fillDrafterSelect(value) {
    const auto = drafters.find((d) => d.installed && d.automatic);
    const isGeniex = (getCurrentStatus() || {}).activeRuntime === 'geniex';
    const noAuto = isGeniex ? 'Auto (no drafter; on GenieX one can slow replies down)'
      : (drafters.some((d) => d.installed && d.repo) ? 'Auto (no drafter; choose one below to use it)' : 'Auto (none downloaded)');
    // The saved choice would leave too little room on the graphics card, so the model is loaded without it.
    const dropped = Boolean(installedItemById[state.editingProfileTarget || '']?.memoryFit?.drafterDropped);
    const noRoom = 'Not used: it leaves too little room for longer chats on this graphics card';
    const options = [
      ['', auto ? `Auto (now: ${drafterName(auto)})` : noAuto, null],
      ['off', 'Off (model answers on its own)', null],
      ...drafters.map((d) => [d.id, drafterLabel(d), d]),
    ];
    if (value && !options.some(([id]) => id === value)) options.push([value, value, null]);
    drafterSelect.innerHTML = '';
    for (const [id, label] of options) {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = label;
      drafterSelect.appendChild(opt);
    }
    drafterSelect.value = value || '';
    if (drafterRadioList) {
      drafterRadioList.innerHTML = '';
      for (const [id, , d] of options) {
        const item = document.createElement('div');
        const active = (value || '') === id;
        item.className = `model-drafter-item${active ? ' active' : ''}`;
        const label = document.createElement('label');
        label.className = 'hf-drafter-label';
        const radio = document.createElement('input');
        radio.type = 'radio';
        radio.name = 'profDrafterRadio';
        radio.value = id;
        radio.checked = active;
        if (d && !d.installed) radio.disabled = true;
        radio.addEventListener('change', () => {
          drafterSelect.value = id;
          savedDrafter = id;
          pickedDrafter = false;
          fillDrafterSelect(id);
          void applyDrafterChoice(id);
        });
        const copy = document.createElement('span');
        copy.className = 'model-drafter-copy';
        const title = document.createElement('strong');
        title.textContent = d
          ? (d.repo ? `${d.method} by ${d.repo.split('/')[0]}` : drafterName(d))
          : (id === '' ? 'Automatic' : (id === 'off' ? 'No drafter' : id));
        copy.appendChild(title);
        const noteParts = d
          ? [
            d.repo ? DRAFTER_SOURCE[d.source] || '' : '',
            d.sizeBytes ? formatSize(d.sizeBytes) : '',
            d.repo && d.installed ? 'On this computer' : '',
            active && dropped ? noRoom : '',
          ].filter(Boolean)
          : [id === '' ? (auto ? `${active && dropped ? 'Found' : 'Uses'} ${drafterName(auto)}` : noAuto) : (id === 'off' ? 'The model answers on its own' : ''), active && dropped ? noRoom : ''].filter(Boolean);
        if (noteParts.length) {
          const note = document.createElement('span');
          note.className = 'subtitle';
          note.textContent = noteParts.join(' · ');
          copy.appendChild(note);
        }
        label.append(radio, copy);
        item.appendChild(label);
        if (d && !d.installed && d.repo) {
          const dlBtn = document.createElement('button');
          dlBtn.type = 'button';
          dlBtn.className = 'btn btn-secondary btn-sm';
          dlBtn.textContent = `Download ${formatSize(d.sizeBytes)}`;
          dlBtn.addEventListener('click', () => {
            drafterStatus.textContent = 'Downloading — progress is shown above.';
            void startPull({ id: d.id, sizeBytes: d.sizeBytes, model: d.file }, '/api/drafters/download', async () => {
              await loadDrafters(true);
            });
          });
          item.appendChild(dlBtn);
        } else if (d && d.installed && d.repo && !active) {
          const delBtn = document.createElement('button');
          delBtn.type = 'button';
          delBtn.className = 'btn btn-quiet btn-sm';
          delBtn.textContent = 'Delete';
          delBtn.addEventListener('click', async () => {
            if (!window.confirm(`Delete drafter '${d.id}'?`)) return;
            try {
              await apiJson('/api/drafters/remove', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id: d.id }),
              });
              await loadDrafters(false);
              await renderDrafterList();
            } catch (err) {
              drafterStatus.textContent = err.message;
            }
          });
          item.appendChild(delBtn);
        }
        drafterRadioList.appendChild(item);
      }
    }
    showDrafterDownload();
  }

  async function applyDrafterChoice(id) {
    const target = profScopeSelect.value || state.editingProfileTarget;
    if (!target) return;
    drafterStatus.textContent = 'Saving drafter choice…';
    try {
      const result = await apiJson('/api/profiles', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key: target, profile: { llama: { drafter: id || null } } }),
      });
      if (result.resolved) state.editingResolved = result.resolved;
      await refreshStatusAndInstalled(); // the memory estimate counts the drafter
      fillDrafterSelect(savedDrafter);
      drafterStatus.textContent = id === 'off'
        ? 'Saved: no drafter.'
        : (id ? 'Saved. Applies on the next reply or model reload.' : 'Saved: automatic drafter.');
    } catch (err) {
      drafterStatus.textContent = `Could not save drafter: ${err.message}`;
    }
  }

  function showDrafterDownload() {
    const d = drafters.find((item) => item.id === drafterSelect.value);
    getDrafterBtn.classList.toggle('hidden', !d || d.installed);
  }

  async function loadDrafters(search = false) {
    const target = state.editingProfileTarget;
    if (!target) return;
    drafterStatus.textContent = search ? 'Checking Hugging Face for compatible drafters…' : '';
    try {
      const data = await apiJson(`/api/drafters?model=${encodeURIComponent(target)}${search ? '&search=1' : ''}`);
      if (target !== state.editingProfileTarget) return;
      drafterField.classList.toggle('hidden', !data.supported);
      drafters = data.drafters || [];
      fillDrafterSelect(pickedDrafter ? drafterSelect.value : savedDrafter);
      if (search && !drafters.some((d) => d.repo)) {
        drafterStatus.textContent = 'No matching drafter found for this model.';
      } else if (search) {
        drafterStatus.textContent = '';
      }
    } catch (err) {
      drafterStatus.textContent = err.message;
    }
  }

  drafterSelect.addEventListener('change', () => {
    pickedDrafter = true;
    showDrafterDownload();
  });
  findDraftersBtn.addEventListener('click', () => void loadDrafters(true));
  getDrafterBtn.addEventListener('click', () => {
    const d = drafters.find((item) => item.id === drafterSelect.value);
    if (!d) return;
    drafterStatus.textContent = 'Downloading — progress is shown below. Save Profile to use it.';
    void startPull({ id: d.id, sizeBytes: d.sizeBytes, model: d.file }, '/api/drafters/download', async () => {
      await loadDrafters(true);
    });
  });

  async function renderDrafterList() {
    const data = await apiJson('/api/drafters').catch(() => null);
    drafterList.innerHTML = '';
    const items = (data && data.drafters) || [];
    if (!items.length) return;
    const table = document.createElement('table');
    table.innerHTML = '<thead><tr><th>Downloaded drafter</th><th>Method</th><th>Size</th><th>Actions</th></tr></thead>';
    const tbody = document.createElement('tbody');
    for (const d of items) {
      const tr = document.createElement('tr');
      for (const text of [d.id, d.method, formatSize(d.sizeBytes)]) {
        const td = document.createElement('td');
        td.textContent = text;
        tr.appendChild(td);
      }
      const td = document.createElement('td');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-danger btn-sm';
      btn.textContent = 'Delete';
      btn.addEventListener('click', async () => {
        if (!window.confirm(`Delete drafter '${d.id}'?`)) return;
        try {
          await apiJson('/api/drafters/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: d.id }),
          });
          await refreshStatusAndInstalled();
        } catch (err) {
          window.alert(err.message);
        }
      });
      td.appendChild(btn);
      tr.appendChild(td);
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    drafterList.appendChild(table);
  }

  function badgeClass(tier) {
    if (tier === 'comfortable' || tier === 'npu_recommended' || tier === 'npu_native') return 'badge badge-ok';
    if (tier === 'tight' || tier === 'gpu_cpu_supported') return 'badge badge-warn';
    if (tier === 'exceeds') return 'badge badge-err';
    return 'badge';
  }

  function applyModelThinkState(modelId) {
    const label = thinkToggle.closest('label');
    const summary = modelId ? state.installedSummaryById[modelId] : null;
    if (summary && summary.thinkSupported === false) {
      thinkToggle.checked = false;
      thinkToggle.disabled = true;
      if (label) label.title = 'Thinking is unsupported for this model (per model profile).';
      return;
    }
    thinkToggle.disabled = false;
    if (label) label.title = 'Show step-by-step reasoning before answering';
    if (modelId && !sessionThinkManualByModel[modelId] && summary && summary.thinkDefaultEnabled) {
      thinkToggle.checked = true;
    } else {
      thinkToggle.checked = localStorage.getItem(THINK_KEY) === 'true';
    }
  }

  function _readInheritedLayer(resolved, selectedScope) {
    const isVariant = Boolean(resolved.variantKey && selectedScope === resolved.variantKey);
    const layer = isVariant ? (resolved.variantProfile || {}) : (resolved.baseProfile || {});
    const presetProf = (resolved.preset && resolved.preset.profile) || {};
    const baseProf = resolved.baseProfile || {};
    const inherited = {};
    const mergeIn = (src) => {
      if (!src || typeof src !== 'object') return;
      for (const [k, v] of Object.entries(src)) {
        if (v && typeof v === 'object' && !Array.isArray(v)) {
          inherited[k] = { ...(inherited[k] || {}), ...v };
        } else if (v != null) {
          inherited[k] = v;
        }
      }
    };
    mergeIn(presetProf);
    if (isVariant) mergeIn(baseProf);
    return { layer, inherited, isVariant };
  }

  const _CONTEXT_STEPS = [4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144];
  const profMemWrap = document.getElementById('profMemWrap');
  const profMemFit = document.getElementById('profMemFit');
  const profMemVram = document.getElementById('profMemVram');
  const profMemDrafter = document.getElementById('profMemDrafter');
  const profMemKv = document.getElementById('profMemKv');
  const profMemRam = document.getElementById('profMemRam');
  const profMemLegend = document.getElementById('profMemLegend');

  function _updateMemoryBar(segs, legendEl, fitPill, mf) {
    const { vramSeg, drafterSeg, kvSeg, ramSeg } = segs;
    const mb = (mf && mf.memoryBreakdown) || {};
    const isUnified = Boolean(mb.unifiedMemory);
    // Every share comes from the server; guessing a missing one here counts it twice.
    const kvVram = Number(mb.kvVramBytes ?? 0);
    const drafterVram = Number(mb.drafterVramBytes ?? 0);
    const modelVram = Number(mb.modelVramBytes ?? 0);
    const ramUsed = Number(mb.ramBytes || 0);
    const vramBudget = Number(mb.vramBudgetBytes || mf?.availVramBytes || mf?.availBytes || 0);
    const totalScale = Math.max(vramBudget, modelVram + drafterVram + kvVram + ramUsed, 1);

    const modelPct = Math.min(100, Math.round((modelVram / totalScale) * 100));
    const drafterPct = Math.min(100 - modelPct, Math.round((drafterVram / totalScale) * 100));
    const kvPct = Math.min(100 - modelPct - drafterPct, Math.round((kvVram / totalScale) * 100));
    const ramPct = Math.min(100 - modelPct - drafterPct - kvPct, Math.round((ramUsed / totalScale) * 100));

    if (fitPill) {
      fitPill.className = badgeClass(mf?.tier);
      fitPill.textContent = mf?.label || 'Unknown';
    }
    if (vramSeg) vramSeg.style.width = `${modelPct}%`;
    if (drafterSeg) drafterSeg.style.width = `${drafterPct}%`;
    if (kvSeg) kvSeg.style.width = `${kvPct}%`;
    if (ramSeg) {
      ramSeg.className = mb.isMoe ? 'hf-mem-ram hf-mem-moe' : 'hf-mem-ram';
      ramSeg.style.width = `${ramPct}%`;
    }
    if (legendEl) {
      const parts = [];
      if (modelVram > 0) parts.push(`<span class="hf-dot hf-dot-vram"></span>${formatSize(modelVram)} ${isUnified ? 'Model (Shared GPU)' : 'Model VRAM'}`);
      if (drafterVram > 0) parts.push(`<span class="hf-dot hf-dot-drafter"></span>${formatSize(drafterVram)} Drafter`);
      if (kvVram > 0) parts.push(`<span class="hf-dot hf-dot-kv"></span>${formatSize(kvVram)} Context`);
      if (ramUsed > 0) parts.push(`<span class="hf-dot hf-dot-ram"></span>${formatSize(ramUsed)} ${mb.isMoe ? 'MoE/RAM spill' : 'System RAM'}`);
      const usedBudget = modelVram + drafterVram + kvVram + (isUnified ? ramUsed : 0);
      if (vramBudget > usedBudget) parts.push(`${formatSize(vramBudget - usedBudget)} free margin`);
      legendEl.innerHTML = parts.join(' · ');
    }
  }

  function _formatContextK(size) {
    const k = size / 1024;
    return Number.isInteger(k) ? `${k}k` : `${k.toFixed(1)}k`;
  }

  function _populateContextSelect(selectedVal, inheritedVal, maxContext, autoContext) {
    if (!profContextSize) return;
    profContextSize.innerHTML = '';
    const autoVal = inheritedVal ?? autoContext;
    const autoOpt = document.createElement('option');
    autoOpt.value = '';
    autoOpt.textContent = autoVal != null && Number(autoVal) > 0
      ? `Automatic [${Number(autoVal).toLocaleString()} (~${Math.round(Number(autoVal) / 1024)}k)]`
      : 'Automatic';
    profContextSize.appendChild(autoOpt);

    const limit = Number(maxContext || 0) > 0 ? Number(maxContext) : 262144;
    const sizes = new Set(_CONTEXT_STEPS.filter((s) => s <= limit));
    if (Number(maxContext || 0) >= 1024) sizes.add(Number(maxContext));
    if (selectedVal != null && Number(selectedVal) >= 1024) sizes.add(Number(selectedVal));

    for (const size of Array.from(sizes).sort((a, b) => a - b)) {
      const opt = document.createElement('option');
      opt.value = String(size);
      opt.textContent = _formatContextK(size);
      profContextSize.appendChild(opt);
    }
    profContextSize.value = selectedVal == null ? '' : String(selectedVal);
  }

  function populateProfileFormFromResolved(resolved) {
    state.editingResolved = resolved;
    const isGeniex = getCurrentStatus() && getCurrentStatus().activeRuntime === 'geniex';
    for (const el of [profReasoningBudgetField, document.getElementById('profReasoningEffortField'), profGpuLayersField, profFlashAttnField, profKvKField, profKvVField]) {
      el.classList.toggle('hidden', isGeniex);
    }
    serverFields.classList.toggle('hidden', isGeniex);
    geniexFields.classList.toggle('hidden', !isGeniex);

    profileEditorTitle.textContent = `Profile — ${resolved.model || resolved.baseRepo}`;
    const layers = (resolved.sources || []).map((s) => (s.kind === 'preset' ? `Preset: ${s.name}` : (s.kind === 'base' ? 'Base Override' : 'Variant Override')));
    profileEditorMeta.textContent = layers.length ? `Active layers: ${layers.join(' → ')}` : 'Using runtime defaults (no preset or overrides)';

    profPresetInfo.innerHTML = '';
    if (resolved.preset) {
      const span = document.createElement('span');
      span.textContent = `${resolved.preset.name} `;
      profPresetInfo.appendChild(span);
      if (resolved.preset.sourceUrl && resolved.preset.sourceUrl.startsWith('https://')) {
        const a = document.createElement('a');
        a.href = resolved.preset.sourceUrl;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = '(publisher card)';
        profPresetInfo.appendChild(a);
      }
    } else {
      profPresetInfo.textContent = resolved.useBuiltinPresets ? 'No built-in preset matched' : 'Built-in presets disabled';
    }

    const prevScope = profScopeSelect.value;
    profScopeSelect.innerHTML = '';
    if (resolved.variantKey) {
      const optV = document.createElement('option');
      optV.value = resolved.variantKey;
      optV.textContent = `This variant only (${resolved.variantKey})`;
      profScopeSelect.appendChild(optV);
    }
    if (resolved.baseRepo) {
      const optB = document.createElement('option');
      optB.value = resolved.baseRepo;
      optB.textContent = `All variants (${resolved.baseRepo})`;
      profScopeSelect.appendChild(optB);
    }
    if (prevScope && [...profScopeSelect.options].some((o) => o.value === prevScope)) {
      profScopeSelect.value = prevScope;
    }

    renderProfileInputsForScope();
    resetVariantProfileBtn.disabled = !resolved.variantKey || !resolved.hasVariantCustom;
    resetModelProfileBtn.disabled = !resolved.hasCustom;
  }

  function showMemoryEstimate(selectedContext) {
    if (!state.editingResolved) return;
    const { inherited } = _readInheritedLayer(state.editingResolved, profScopeSelect.value);
    const item = installedItemById[state.editingProfileTarget || ''];
    const maxCtx = Number(item?.nativeContext || item?.summary?.effectiveContextTokens || 0);
    const autoCtx = item?.memoryFit?.autoContext ?? item?.memoryFit?.recommendedContext ?? item?.summary?.effectiveContextTokens ?? null;
    _populateContextSelect(selectedContext, inherited.contextSize, maxCtx, autoCtx);
    if (profMemWrap) {
      const mf = item?.memoryFit;
      const hasMem = Boolean(mf && (mf.memoryBreakdown || mf.estimatedNeedBytes || mf.tier));
      profMemWrap.classList.toggle('hidden', !hasMem);
      if (hasMem) {
        _updateMemoryBar(
          { vramSeg: profMemVram, drafterSeg: profMemDrafter, kvSeg: profMemKv, ramSeg: profMemRam },
          profMemLegend,
          profMemFit,
          mf,
        );
      }
    }
  }

  function renderProfileInputsForScope() {
    if (!state.editingResolved) return;
    const { layer, inherited } = _readInheritedLayer(state.editingResolved, profScopeSelect.value);
    const lSamp = layer.sampling || {};
    const iSamp = inherited.sampling || {};
    const lThink = layer.think || {};
    const iThink = inherited.think || {};
    const lLlama = layer.llama || {};
    const iLlama = inherited.llama || {};

    const numVal = (v) => (v == null ? '' : String(v));
    const phVal = (v, fallback = 'Inherit') => (v == null ? fallback : `Inherit (${v})`);

    profSystemPrompt.value = layer.systemPrompt || '';
    profSystemPrompt.placeholder = inherited.systemPrompt ? `Inherit (${String(inherited.systemPrompt).slice(0, 60)}…)` : 'Inherit default local assistant prompt';
    const item = installedItemById[state.editingProfileTarget || ''];
    showMemoryEstimate(layer.contextSize);
    profMaxTokens.value = numVal(layer.maxTokens);
    profMaxTokens.placeholder = phVal(inherited.maxTokens);
    profTemperature.value = numVal(lSamp.temperature);
    profTemperature.placeholder = phVal(iSamp.temperature);
    temperaturePlaceholder = typeof iSamp.temperature === 'number' ? iSamp.temperature : 0.8;
    if (profTemperatureSlider) {
      const tVal = typeof lSamp.temperature === 'number' ? lSamp.temperature : temperaturePlaceholder;
      profTemperatureSlider.value = String(Math.max(0, Math.min(2, tVal)));
    }
    profTopP.value = numVal(lSamp.top_p);
    profTopP.placeholder = phVal(iSamp.top_p);
    profTopK.value = numVal(lSamp.top_k);
    profTopK.placeholder = phVal(iSamp.top_k);
    profMinP.value = numVal(lSamp.min_p);
    profMinP.placeholder = phVal(iSamp.min_p);
    profRepeatPenalty.value = numVal(lSamp.repeat_penalty);
    profRepeatPenalty.placeholder = phVal(iSamp.repeat_penalty);
    profPresencePenalty.value = numVal(lSamp.presence_penalty);
    profPresencePenalty.placeholder = phVal(iSamp.presence_penalty);

    profThinkSupported.value = lThink.supported === true ? 'true' : (lThink.supported === false ? 'false' : '');
    profThinkDefault.value = lThink.defaultEnabled === true ? 'true' : (lThink.defaultEnabled === false ? 'false' : '');
    profReasoningBudget.value = numVal(lThink.reasoningBudget);
    profReasoningBudget.placeholder = phVal(iThink.reasoningBudget, 'Inherit (-1 = unrestricted)');
    const effort = document.getElementById('profReasoningEffort');
    effort.value = lThink.reasoningEffort || '';
    effort.options[0].textContent = phVal(iThink.reasoningEffort, "Inherit (model's default)");

    profGpuLayers.value = numVal(lLlama.gpuLayers);
    profGpuLayers.placeholder = phVal(iLlama.gpuLayers, 'Inherit auto-fit');
    profFlashAttn.value = lLlama.flashAttn || '';
    profKvK.value = lLlama.kvCacheTypeK || '';
    profKvV.value = lLlama.kvCacheTypeV || '';
    const kvRam = document.getElementById('profKvRam');
    kvRam.value = lLlama.noKvOffload == null ? '' : String(lLlama.noKvOffload);
    kvRam.options[0].textContent = `Inherit (${iLlama.noKvOffload ? 'system RAM' : 'graphics card'})`;
    document.getElementById('profKvRamField').classList.toggle('hidden', (getCurrentStatus() || {}).activeRuntime !== 'llama-cuda' && lLlama.noKvOffload == null);
    for (const [key, id] of Object.entries(SERVER_INPUTS)) {
      const input = document.getElementById(id);
      input.value = numVal(lLlama[key]);
      if (iLlama[key] != null && key !== 'extraOptions') input.placeholder = `Inherit (${iLlama[key]})`;
    }
    const resolved = state.editingResolved;
    const isGeniex = (getCurrentStatus() || {}).activeRuntime === 'geniex';
    const llamaLayer = (resolved.variantProfile && resolved.variantProfile.llama) || (resolved.baseProfile && resolved.baseProfile.llama) || {};
    const hasSavedMoe = Boolean(llamaLayer.moeMode || llamaLayer.moeCacheMib != null || llamaLayer.nCpuMoe != null || llamaLayer.cpuShare != null);
    const showMoe = !isGeniex && Boolean((item && item.isMoe) || hasSavedMoe);
    profMoeModeField?.classList.toggle('hidden', !showMoe);
    profMoeAdvancedFields?.classList.toggle('hidden', !showMoe);
    for (const [key, id] of Object.entries(GENIEX_INPUTS)) {
      document.getElementById(id).value = (layer.geniex || {})[key] || '';
    }
    if (profMoeMode) profMoeMode.value = lLlama.moeMode || '';
    savedDrafter = lLlama.drafter || '';
    pickedDrafter = false;
    fillDrafterSelect(savedDrafter);
  }

  async function openProfileEditor(target) {
    state.editingProfileTarget = target;
    state.selectedModelTarget = target;
    profileSaveStatus.textContent = '';
    drafters = [];
    profScopeSelect.innerHTML = '';
    refreshInstalledListSelection();
    syncDetailActions(target);
    profileEditorCard.classList.remove('hidden');
    if (libraryEmpty) libraryEmpty.classList.add('hidden');
    const resolved = await apiJson(`/api/profiles/resolve?model=${encodeURIComponent(target)}`);
    if (state.editingProfileTarget !== target) return;
    useBuiltinPresetsToggle.checked = Boolean(resolved.useBuiltinPresets);
    populateProfileFormFromResolved(resolved);
    syncDetailActions(target);
    await loadDrafters(false);
    if ((getCurrentStatus() || {}).activeRuntime !== 'geniex') {
      await loadDrafters(true);
    }
  }

  function renderInstalledTable(models) {
    installedList.innerHTML = '';
    state.installedSummaryById = {};
    installedItemById = {};
    void renderDrafterList();

    const isLlama = getCurrentStatus() && getCurrentStatus().activeRuntime !== 'geniex';
    const items = [];
    for (const m of models) {
      const precs = m.precisions || [];
      for (const p of (precs.length ? precs : [null])) {
        if (!p) continue;
        const variantMeta = (m.variants && m.variants[p]) || {};
        const isExternal = Boolean(variantMeta.external || m.externalModelId);
        const target = isExternal ? (m.externalModelId || m.name) : `${m.name}:${p}`;
        const summary = Object.assign({}, variantMeta.profileSummary || m.profileSummary || {});
        summary.effectiveContextTokens = variantMeta.effectiveContextTokens || m.effectiveContextTokens || null;
        state.installedSummaryById[target] = summary;
        const sizeBytes = variantMeta.sizeBytes || (precs.length <= 1 ? m.sizeBytes : 0);
        const isLinked = Boolean(isLlama && !isExternal && variantMeta.managed === false);
        const isLoaded = Boolean(isLlama && (getCurrentStatus()?.loadedModel === target || isExternal) && getCurrentStatus()?.serverRunning);
        const runtimeLabel = m.runtime === 'qairt' ? 'QAIRT (NPU)' : (m.runtime || '');
        const ggufMeta = variantMeta.ggufMeta || {};
        const expertCount = Number(ggufMeta.expertCount || 0);
        const isMoe = expertCount > 0 || /-A\d+B\b|moe/i.test(String(m.name || ''));
        const entry = {
          target,
          name: m.name,
          precision: p,
          runtimeLabel,
          type: m.type || '',
          nativeContext: Number(ggufMeta.contextLength || 0) || null,
          memoryFit: variantMeta.memoryFit || m.memoryFit || null,
          expertCount,
          isMoe,
          sizeBytes,
          summary,
          isExternal,
          isLinked,
          isLoaded,
          missingOnDisk: Boolean(variantMeta.missingOnDisk),
        };
        items.push(entry);
        installedItemById[target] = entry;
      }
    }

    if (!items.length) {
      activeDetailTarget = null;
      state.selectedModelTarget = null;
      state.editingProfileTarget = null;
      profileEditorCard.classList.add('hidden');
      if (libraryEmpty) libraryEmpty.classList.remove('hidden');
      return;
    }

    if (libraryEmpty) libraryEmpty.classList.add('hidden');
    const selectedTarget = items.some((x) => x.target === state.selectedModelTarget)
      ? state.selectedModelTarget
      : (items.some((x) => x.target === modelSelect.value) ? modelSelect.value : items[0].target);
    state.selectedModelTarget = selectedTarget;

    for (const item of items) {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'panel-row';
      row.dataset.target = item.target;
      row.setAttribute('aria-pressed', String(item.target === selectedTarget));

      const head = document.createElement('span');
      head.className = 'panel-row-head';
      const title = document.createElement('strong');
      title.textContent = item.name;
      head.appendChild(title);
      if (item.isLoaded) {
        const badge = document.createElement('span');
        badge.className = 'status-badge';
        badge.dataset.state = 'ready';
        badge.textContent = 'Answering';
        head.appendChild(badge);
      } else if (modelSelect.value === item.target) {
        const badge = document.createElement('span');
        badge.className = 'status-badge';
        badge.dataset.state = 'running';
        badge.textContent = 'Chosen';
        head.appendChild(badge);
      } else if (item.isExternal) {
        const badge = document.createElement('span');
        badge.className = 'status-badge';
        badge.textContent = 'External';
        head.appendChild(badge);
      } else if (item.missingOnDisk) {
        const badge = document.createElement('span');
        badge.className = 'status-badge';
        badge.dataset.state = 'failed';
        badge.textContent = 'Missing';
        head.appendChild(badge);
      }

      const meta = document.createElement('span');
      meta.className = 'subtitle';
      meta.textContent = [
        item.isMoe ? 'MoE' : '',
        item.precision,
        item.sizeBytes ? formatSize(item.sizeBytes) : '',
        item.runtimeLabel,
        item.isLinked ? 'Linked' : '',
        item.summary.hasCustom ? 'Custom' : (item.summary.presetName || ''),
      ].filter(Boolean).join(' · ');

      row.append(head, meta);
      row.addEventListener('click', () => {
        void openProfileEditor(item.target);
        row.focus({ preventScroll: true });
      });
      installedList.appendChild(row);
    }

    if (state.editingProfileTarget !== selectedTarget || profileEditorCard.classList.contains('hidden')) {
      void openProfileEditor(selectedTarget);
    } else {
      syncDetailActions(selectedTarget);
      showMemoryEstimate(profContextSize?.value || null); // keeps what is typed in the form
    }
  }

  async function loadAihubList() {
    aihubList.textContent = 'Loading Qualcomm AI Hub list…';
    try {
      const data = await apiJson(`/api/models/aihub?all=${aihubAllToggle.checked ? '1' : '0'}`);
      const models = data.models || [];
      aihubList.innerHTML = '';
      if (!models.length) {
        aihubList.textContent = 'No Qualcomm AI Hub models returned for this filter.';
        return;
      }
      const table = document.createElement('table');
      table.innerHTML = '<thead><tr><th>Model</th><th>Type</th><th>Compatibility</th><th>Memory Estimate</th><th>Action</th></tr></thead>';
      const tbody = document.createElement('tbody');

      for (const m of models) {
        const tr = document.createElement('tr');
        const tdN = document.createElement('td');
        tdN.textContent = m.name;
        const tdT = document.createElement('td');
        tdT.textContent = m.type;
        const tdC = document.createElement('td');
        const cb = document.createElement('span');
        cb.className = badgeClass(m.compatibility?.status);
        cb.textContent = m.compatibility?.label || 'QAIRT';
        tdC.appendChild(cb);
        const tdM = document.createElement('td');
        const mb = document.createElement('span');
        mb.className = badgeClass(m.memoryFit?.tier);
        mb.textContent = m.memoryFit?.label || 'Unknown';
        tdM.appendChild(mb);

        const tdA = document.createElement('td');
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn btn-primary btn-sm';
        btn.textContent = 'Download';
        btn.addEventListener('click', () => {
          void startPull({ model: m.name, modelHub: 'aihub' });
        });
        tdA.appendChild(btn);
        tr.append(tdN, tdT, tdC, tdM, tdA);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      aihubList.appendChild(table);
    } catch (err) {
      aihubList.textContent = `Failed to load AI Hub models: ${err.message}`;
    }
  }

  let inspectRequest = 0;

  async function inspectHfRepo(repoId) {
    const req = ++inspectRequest;
    const hfInspectSummary = document.getElementById('hfInspectSummary');
    const hfOpenPageLink = document.getElementById('hfOpenPageLink');
    const hfInspectFacts = document.getElementById('hfInspectFacts');
    const hfInspectMoeNote = document.getElementById('hfInspectMoeNote');
    const shortName = repoId.split('/').pop();
    const owner = repoId.split('/')[0];
    hfInspectWrap.classList.remove('hidden');
    hfInspectTitle.textContent = shortName;
    if (hfInspectSummary) hfInspectSummary.textContent = `By ${owner} · Loading versions…`;
    if (hfOpenPageLink) {
      hfOpenPageLink.href = `https://huggingface.co/${repoId}`;
      hfOpenPageLink.classList.remove('hidden');
    }
    hfInspectNote.textContent = '';
    if (hfInspectFacts) hfInspectFacts.innerHTML = '';
    if (hfInspectMoeNote) hfInspectMoeNote.classList.add('hidden');
    hfVariantsTable.innerHTML = '';
    try {
      const data = await apiJson(`/api/models/hf/inspect?repo=${encodeURIComponent(repoId)}`);
      if (req !== inspectRequest) return;
      const variants = data.variants || [];
      const tags = [];
      if (data.isVlm) tags.push('Vision');
      if (data.isMoe) tags.push('MoE');
      if (data.gated) tags.push('Gated');
      hfInspectTitle.textContent = shortName;
      const best = variants.find((v) => v.recommended) || variants[0] || null;
      if (hfInspectSummary) {
        const parts = [`By ${owner}`];
        if (tags.length) parts.push(tags.join(' · '));
        hfInspectSummary.textContent = parts.join(' · ');
      }
      hfInspectNote.textContent = data.gated
        ? 'This model asks you to accept its terms on Hugging Face first. Open its page, accept them, then configure `hf auth login` / HF_TOKEN.'
        : '';

      renderFacts(hfInspectFacts, [
        ['Type', [data.architecture, data.parameters ? `${compactFmt.format(data.parameters)} parameters` : '', data.isVlm ? 'Vision' : '', data.isMoe ? 'MoE' : ''].filter(Boolean).join(', ')],
        ['Longest context', data.contextLength ? `${Number(data.contextLength).toLocaleString()} tokens` : ''],
        ['Made from', Array.isArray(data.baseModels) && data.baseModels.length ? data.baseModels.join(', ') : ''],
        ['License', data.license || ''],
        ['Popularity', (data.downloads || data.likes) ? `${compactFmt.format(data.downloads || 0)} downloads, ${compactFmt.format(data.likes || 0)} likes` : ''],
        ['Updated', data.updatedAt ? new Date(data.updatedAt).toLocaleDateString() : ''],
      ]);
      if (hfInspectMoeNote) {
        hfInspectMoeNote.classList.toggle('hidden', !data.isMoe);
        if (data.isMoe) {
          hfInspectMoeNote.textContent = 'Mixture of experts: if a version is larger than your GPU, llama.cpp can keep experts in system RAM while context and a compatible drafter run on the GPU.';
        }
      }

      if (!variants.length) {
        hfVariantsTable.textContent = 'This model has no GGUF versions available to download.';
        return;
      }

      let selected = best;
      const availableDrafters = data.drafters || [];
      const recommendedDrafter = () => availableDrafters.find((d) => d.id === selected.recommendedDrafter) || null;
      let selectedDrafter = recommendedDrafter();
      let drafterPicked = false;
      const isPrimaryQuant = (v) => v === best || !/^(?:UD-)?(?:I?Q[1-3]_|BF16$|F16$|F32$)/i.test(v.precision);
      const primaryVariants = variants.filter(isPrimaryQuant);
      let showAllQuants = primaryVariants.length === 0 || variants.length <= 6;

      const listCol = document.createElement('div');
      listCol.className = 'hf-quant-col';
      const listEl = document.createElement('div');
      listEl.className = 'hf-quant-list';
      const toggleBtn = document.createElement('button');
      toggleBtn.type = 'button';
      toggleBtn.className = 'btn btn-secondary btn-sm hf-quant-more';
      const detailEl = document.createElement('div');
      detailEl.className = 'hf-quant-detail';

      const fmtCtx = (ctx) => {
        if (!ctx) return 'Auto';
        if (ctx >= 1024) return `${Math.round(ctx / 1024)}K`;
        return `${ctx}`;
      };

      const top = document.createElement('div');
      top.className = 'hf-detail-head';
      const detailTitle = document.createElement('strong');
      const fitPill = document.createElement('span');
      top.append(detailTitle, fitPill);

      const barTrack = document.createElement('div');
      barTrack.className = 'hf-mem-track';
      const vramSeg = document.createElement('div');
      vramSeg.className = 'hf-mem-vram';
      vramSeg.style.width = '0%';
      const drafterSeg = document.createElement('div');
      drafterSeg.className = 'hf-mem-drafter';
      drafterSeg.style.width = '0%';
      const kvSeg = document.createElement('div');
      kvSeg.className = 'hf-mem-kv';
      kvSeg.style.width = '0%';
      const ramSeg = document.createElement('div');
      ramSeg.className = 'hf-mem-ram';
      ramSeg.style.width = '0%';
      barTrack.append(vramSeg, drafterSeg, kvSeg, ramSeg);

      const legend = document.createElement('div');
      legend.className = 'hf-mem-legend';
      const metaRow = document.createElement('div');
      metaRow.className = 'hf-detail-meta';
      const drafterWrap = document.createElement('div');
      const actionWrap = document.createElement('div');
      const advisorWrap = document.createElement('div');
      detailEl.append(top, barTrack, legend, metaRow, drafterWrap, actionWrap, advisorWrap);

      // The fit beside the chosen drafter, which shares the memory; on its own without one.
      const fitOf = (v) => (selectedDrafter && v.withDrafter?.[selectedDrafter.id]) || v;

      const renderDetail = () => {
        if (!selected) return;
        const { memoryFit: mf = {}, codingFit } = fitOf(selected);
        detailTitle.textContent = `How ${selected.precision} runs on your machine`;
        _updateMemoryBar({ vramSeg, drafterSeg, kvSeg, ramSeg }, legend, fitPill, mf);

        metaRow.innerHTML = '';
        const ctxChip = document.createElement('span');
        ctxChip.className = 'badge';
        ctxChip.textContent = `Context: Auto (${fmtCtx(mf.recommendedContext)})`;
        const codeChip = document.createElement('span');
        codeChip.className = badgeClass(codingFit?.tier);
        codeChip.textContent = `Coding: ${codingFit?.label || 'Unknown'}`;
        const compChip = document.createElement('span');
        compChip.className = badgeClass(selected.compatibility?.status);
        compChip.textContent = selected.compatibility?.label || '';
        metaRow.append(ctxChip, codeChip, compChip);
        if (selected.measured) {
          const meas = document.createElement('span');
          meas.className = 'badge badge-ok';
          meas.textContent = 'Measured';
          metaRow.appendChild(meas);
        }

        drafterWrap.innerHTML = '';
        if (availableDrafters.length) {
          const dWrap = document.createElement('div');
          dWrap.className = 'hf-drafter-box';
          const dTitle = document.createElement('div');
          dTitle.className = 'subtitle';
          dTitle.textContent = 'Compatible drafters (optional helper models for faster replies):';
          dWrap.appendChild(dTitle);

          const opts = [null, ...availableDrafters];
          for (const d of opts) {
            const row = document.createElement('div');
            row.className = `hf-drafter-opt${selectedDrafter === d ? ' active' : ''}`;
            const label = document.createElement('label');
            label.className = 'hf-drafter-label';
            const radio = document.createElement('input');
            radio.type = 'radio';
            radio.name = 'hfInspectDrafter';
            radio.checked = selectedDrafter === d;
            radio.addEventListener('change', () => {
              drafterPicked = true;
              selectedDrafter = d;
              renderList();
              renderDetail();
            });
            const copy = document.createElement('span');
            copy.className = 'hf-drafter-copy';
            if (d) {
              const heading = document.createElement('span');
              heading.className = 'hf-drafter-heading';
              const strong = document.createElement('strong');
              strong.textContent = `${d.method} by ${d.repo.split('/')[0]}`;
              heading.appendChild(strong);
              if (d === recommendedDrafter()) {
                const rec = document.createElement('span');
                rec.className = 'badge badge-ok';
                rec.textContent = 'Recommended';
                heading.appendChild(rec);
              }
              copy.appendChild(heading);
              const meta = document.createElement('span');
              meta.className = 'subtitle';
              meta.textContent = [DRAFTER_SOURCE[d.source], formatSize(d.sizeBytes)].filter(Boolean).join(' · ');
              copy.appendChild(meta);
            } else {
              const strong = document.createElement('strong');
              strong.textContent = 'Model only';
              const meta = document.createElement('span');
              meta.className = 'subtitle';
              meta.textContent = 'Download without a drafter';
              copy.append(strong, meta);
            }
            label.append(radio, copy);
            row.appendChild(label);
            if (d && d.installed) {
              const dlBadge = document.createElement('span');
              dlBadge.className = 'badge badge-ok';
              dlBadge.textContent = 'Downloaded';
              row.appendChild(dlBadge);
            } else if (d && !d.installed) {
              const onlyBtn = document.createElement('button');
              onlyBtn.type = 'button';
              onlyBtn.className = 'btn btn-quiet btn-sm';
              onlyBtn.textContent = 'Download only';
              onlyBtn.addEventListener('click', (ev) => {
                ev.preventDefault();
                void startPull({ id: d.id, sizeBytes: d.sizeBytes }, '/api/drafters/download', () => inspectHfRepo(repoId));
              });
              row.appendChild(onlyBtn);
            }
            dWrap.appendChild(row);
          }
          drafterWrap.appendChild(dWrap);
        }

        actionWrap.innerHTML = '';
        const actionRow = document.createElement('div');
        actionRow.className = 'hf-detail-actions';
        const info = document.createElement('span');
        info.className = 'subtitle';
        const infoParts = [];
        if (selected.isSplit) infoParts.push(`${selected.splitCount} split shards`);
        if (selected.projectorBytes > 0) infoParts.push(`Includes ${formatSize(selected.projectorBytes)} vision projector`);
        info.textContent = infoParts.join(' · ');

        const variantTarget = `${data.repo}:${selected.precision}`;
        const installedKey = Object.keys(state.installedSummaryById || {}).find(
          (k) => k.toLowerCase() === variantTarget.toLowerCase(),
        );
        if (installedKey && !(selectedDrafter && !selectedDrafter.installed)) {
          const onPc = document.createElement('span');
          onPc.className = 'badge badge-ok';
          onPc.textContent = 'On this computer';
          actionRow.append(info, onPc);
        } else {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn btn-primary';
          const needsDrafterDl = selectedDrafter && !selectedDrafter.installed;
          const dlBytes = (installedKey ? 0 : Number(selected.totalBytes || 0))
            + (needsDrafterDl ? Number(selectedDrafter.sizeBytes || 0) : 0);
          btn.textContent = installedKey
            ? `Download ${selectedDrafter.method} (${formatSize(dlBytes)})`
            : (needsDrafterDl
              ? `Download ${selected.precision} + drafter (${formatSize(dlBytes)})`
              : `Download ${selected.precision} (${formatSize(dlBytes)})`);
          btn.addEventListener('click', () => {
            const { precision, totalBytes } = selected;
            const drafter = selectedDrafter;
            // The drafter picked here is the one to use: saved as this version's choice, unless Automatic uses it anyway.
            const useDrafter = async () => {
              const { drafters: found = [] } = await apiJson(`/api/drafters?model=${encodeURIComponent(installedKey || variantTarget)}`);
              if (found.find((d) => d.installed && d.automatic)?.id === drafter.id) return;
              await apiJson('/api/profiles', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ key: installedKey || variantTarget, profile: { llama: { drafter: drafter.id } } }),
              });
              await refreshStatusAndInstalled();
            };
            const pullModel = (hasDrafter) => startPull(
              { model: data.repo, precision, modelHub: 'hf', expectedBytes: totalBytes || 0 },
              '/api/models/pull',
              async (ok) => { if (ok && hasDrafter) await useDrafter(); },
            );
            if (!needsDrafterDl) {
              void pullModel(Boolean(drafter));
              return;
            }
            void startPull({ id: drafter.id, sizeBytes: drafter.sizeBytes, model: drafter.file }, '/api/drafters/download', async (ok) => {
              if (!installedKey) {
                await pullModel(ok);
                return;
              }
              if (ok) await useDrafter();
              await inspectHfRepo(repoId);
            });
          });
          actionRow.append(info, btn);
        }
        actionWrap.appendChild(actionRow);

        advisorWrap.innerHTML = '';
        if (data.runtimeAdvisorNote) {
          const adv = document.createElement('details');
          adv.className = 'hf-advisor-details';
          adv.innerHTML = `<summary>How estimates are calculated</summary><p class="subtitle"></p>`;
          adv.querySelector('p').textContent = data.runtimeAdvisorNote;
          advisorWrap.appendChild(adv);
        }
      };

      const renderList = () => {
        listEl.innerHTML = '';
        const visible = showAllQuants ? variants : primaryVariants;
        for (const v of visible) {
          const row = document.createElement('button');
          row.type = 'button';
          row.className = `hf-quant-row${selected === v ? ' active' : ''}`;

          const left = document.createElement('span');
          left.className = 'hf-quant-left';
          const qTag = document.createElement('strong');
          qTag.textContent = v.precision;
          left.appendChild(qTag);
          if (v.recommended) {
            const bestPill = document.createElement('span');
            bestPill.className = 'badge badge-ok';
            bestPill.textContent = 'Best';
            left.appendChild(bestPill);
          }
          const { memoryFit, codingFit } = fitOf(v);
          const fitPill = document.createElement('span');
          fitPill.className = badgeClass(memoryFit?.tier);
          fitPill.textContent = memoryFit?.offloadMode === 'full_gpu'
            ? `GPU · ${fmtCtx(memoryFit?.recommendedContext)}`
            : (memoryFit?.memoryBreakdown?.isMoe && memoryFit?.tier === 'tight'
              ? `GPU + MoE RAM · ${fmtCtx(memoryFit?.recommendedContext)}`
              : (memoryFit?.offloadMode === 'partial_offload' ? `GPU + RAM, slower · ${fmtCtx(memoryFit?.recommendedContext)}`
              : memoryFit?.tier === 'exceeds' ? 'Too big' : (codingFit?.label || memoryFit?.tier || '')));
          left.appendChild(fitPill);

          const right = document.createElement('span');
          right.className = 'hf-quant-right';
          right.textContent = formatSize(v.totalBytes);

          row.append(left, right);
          row.addEventListener('click', () => {
            selected = v;
            if (!drafterPicked) selectedDrafter = recommendedDrafter();
            renderList();
            renderDetail();
          });
          listEl.appendChild(row);
        }
        const hiddenCount = variants.length - primaryVariants.length;
        if (hiddenCount > 0) {
          toggleBtn.classList.remove('hidden');
          toggleBtn.textContent = showAllQuants
            ? `Show recommended quants (${primaryVariants.length})`
            : `Show all ${variants.length} quants (+${hiddenCount} low-bit / FP16)`;
        } else {
          toggleBtn.classList.add('hidden');
        }
      };

      toggleBtn.addEventListener('click', () => {
        showAllQuants = !showAllQuants;
        if (!showAllQuants && !primaryVariants.includes(selected)) {
          selected = best;
          if (!drafterPicked) selectedDrafter = recommendedDrafter();
          renderDetail();
        }
        renderList();
      });

      renderList();
      renderDetail();
      listCol.append(listEl, toggleBtn);
      hfVariantsTable.append(listCol, detailEl);
    } catch (err) {
      hfInspectTitle.textContent = repoId;
      hfInspectNote.textContent = err.message;
    }
  }

  async function startPull(payload, url = '/api/models/pull', onDone = null) {
    if (state.activePullTimer) {
      clearTimeout(state.activePullTimer);
      state.activePullTimer = null;
    }
    pullBanner.classList.remove('hidden');
    pullTitle.textContent = `Downloading ${payload.model}${payload.precision ? `:${payload.precision}` : ''}…`;
    pullPct.textContent = '0%';
    pullBar.style.width = '0%';
    pullMsg.textContent = 'Starting…';

    try {
      const job = await apiJson(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!job.id || job.status !== 'running') {
        pullPct.textContent = `${job.percent ?? 100}%`;
        pullBar.style.width = `${job.percent ?? 100}%`;
        pullMsg.textContent = job.error || job.message || '';
        pullTitle.textContent = job.status === 'failed'
          ? `Failed: ${job.target || payload.model}`
          : `Completed: ${job.target || payload.model}`;
        await refreshStatusAndInstalled();
        return;
      }

      const poll = async () => {
        try {
          const st = await apiJson(`/api/models/jobs/${encodeURIComponent(job.id)}`);
          pullPct.textContent = `${st.percent || 0}%`;
          pullBar.style.width = `${st.percent || 0}%`;
          pullMsg.textContent = st.error || st.message || '';
          if (st.status === 'running') {
            state.activePullTimer = setTimeout(poll, 1000);
            return;
          }
          pullTitle.textContent = st.status === 'completed'
            ? `Completed: ${st.target}`
            : `Failed: ${st.target}`;
          await refreshStatusAndInstalled();
          if (onDone) await onDone(st.status === 'completed');
        } catch (err) {
          pullMsg.textContent = err.message;
        }
      };
      state.activePullTimer = setTimeout(poll, 700);
    } catch (err) {
      pullTitle.textContent = 'Pull failed to start';
      pullMsg.textContent = err.message;
    }
  }

  return {
    badgeClass,
    applyModelThinkState,
    openProfileEditor,
    populateProfileFormFromResolved,
    renderProfileInputsForScope,
    renderInstalledTable,
    loadAihubList,
    inspectHfRepo,
    startPull,
  };
}
