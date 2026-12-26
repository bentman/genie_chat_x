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
  const findDraftersBtn = document.getElementById('findDraftersBtn');
  const getDrafterBtn = document.getElementById('getDrafterBtn');
  const drafterStatus = document.getElementById('drafterStatus');
  const drafterList = document.getElementById('drafterList');
  const serverFields = document.getElementById('profServerFields');
  const geniexFields = document.getElementById('profGeniexFields');
  const GENIEX_INPUTS = { compute: 'profCompute', powerMode: 'profPowerMode' };
  const serverLogDetails = document.getElementById('serverLogDetails');
  const serverLog = document.getElementById('serverLog');
  const SERVER_INPUTS = {
    parallel: 'profParallel', cacheRam: 'profCacheRam', cpuShare: 'profCpuShare',
    idleSleep: 'profIdleSleep', extraOptions: 'profExtraOptions',
  };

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
    model: 'from the model itself', reviewed: 'checked', 'built-in': 'built into the model',
    declared: 'made for this model', base: 'made for a related model',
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
    const noAuto = isGeniex ? 'Auto (no drafter; on GenieX one can slow replies down)' : 'Auto (none downloaded)';
    const options = [
      ['', auto ? `Auto (now: ${drafterName(auto)})` : noAuto],
      ['off', 'Off'],
      ...drafters.map((d) => [d.id, drafterLabel(d)]),
    ];
    if (value && !options.some(([id]) => id === value)) options.push([value, value]);
    drafterSelect.innerHTML = '';
    for (const [id, label] of options) {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = label;
      drafterSelect.appendChild(opt);
    }
    drafterSelect.value = value || '';
    showDrafterDownload();
  }

  function showDrafterDownload() {
    const d = drafters.find((item) => item.id === drafterSelect.value);
    getDrafterBtn.classList.toggle('hidden', !d || d.installed);
  }

  async function loadDrafters(search = false) {
    const target = state.editingProfileTarget;
    if (!target) return;
    drafterStatus.textContent = search ? 'Searching Hugging Face…' : '';
    try {
      const data = await apiJson(`/api/drafters?model=${encodeURIComponent(target)}${search ? '&search=1' : ''}`);
      if (target !== state.editingProfileTarget) return;
      drafterField.classList.toggle('hidden', !data.supported);
      drafters = data.drafters || [];
      fillDrafterSelect(pickedDrafter ? drafterSelect.value : savedDrafter);
      drafterStatus.textContent = search && !drafters.some((d) => d.repo) ? 'No drafter found for this model.' : '';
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

  function populateProfileFormFromResolved(resolved) {
    state.editingResolved = resolved;
    const isGeniex = getCurrentStatus() && getCurrentStatus().activeRuntime === 'geniex';
    for (const el of [profReasoningBudgetField, profGpuLayersField, profFlashAttnField, profKvKField, profKvVField]) {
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
    profContextSize.value = numVal(layer.contextSize);
    profContextSize.placeholder = phVal(inherited.contextSize);
    profMaxTokens.value = numVal(layer.maxTokens);
    profMaxTokens.placeholder = phVal(inherited.maxTokens);
    profTemperature.value = numVal(lSamp.temperature);
    profTemperature.placeholder = phVal(iSamp.temperature);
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

    profGpuLayers.value = numVal(lLlama.gpuLayers);
    profGpuLayers.placeholder = phVal(iLlama.gpuLayers, 'Inherit auto-fit');
    profFlashAttn.value = lLlama.flashAttn || '';
    profKvK.value = lLlama.kvCacheTypeK || '';
    profKvV.value = lLlama.kvCacheTypeV || '';
    for (const [key, id] of Object.entries(SERVER_INPUTS)) {
      const input = document.getElementById(id);
      input.value = numVal(lLlama[key]);
      if (iLlama[key] != null && key !== 'extraOptions') input.placeholder = `Inherit (${iLlama[key]})`;
    }
    for (const [key, id] of Object.entries(GENIEX_INPUTS)) {
      document.getElementById(id).value = (layer.geniex || {})[key] || '';
    }
    savedDrafter = lLlama.drafter || '';
    pickedDrafter = false;
    fillDrafterSelect(savedDrafter);
  }

  async function openProfileEditor(target) {
    state.editingProfileTarget = target;
    profileSaveStatus.textContent = '';
    drafters = [];
    profScopeSelect.innerHTML = '';
    const resolved = await apiJson(`/api/profiles/resolve?model=${encodeURIComponent(target)}`);
    useBuiltinPresetsToggle.checked = Boolean(resolved.useBuiltinPresets);
    populateProfileFormFromResolved(resolved);
    profileEditorCard.classList.remove('hidden');
    profileEditorCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    await loadDrafters();
  }

  function renderInstalledTable(models) {
    installedList.innerHTML = '';
    state.installedSummaryById = {};
    void renderDrafterList();
    if (!models.length) {
      installedList.textContent = 'No models installed yet.';
      return;
    }
    const table = document.createElement('table');
    table.innerHTML = '<thead><tr><th>Model</th><th>Runtime</th><th>Type</th><th>Precision</th><th>Size</th><th>Actions</th></tr></thead>';
    const tbody = document.createElement('tbody');
    const isLlama = getCurrentStatus() && getCurrentStatus().activeRuntime !== 'geniex';

    for (const m of models) {
      const precs = m.precisions || [];
      for (const p of (precs.length ? precs : [null])) {
        const tr = document.createElement('tr');
        const tdName = document.createElement('td');
        tdName.textContent = m.name;
        const tdRt = document.createElement('td');
        tdRt.textContent = m.runtime === 'qairt' ? 'QAIRT (NPU)' : m.runtime;
        const tdType = document.createElement('td');
        tdType.textContent = m.type;
        const tdPrecs = document.createElement('td');
        tdPrecs.textContent = p || '';
        const variantMeta = (p && m.variants && m.variants[p]) || {};
        const tdSize = document.createElement('td');
        const sizeBytes = variantMeta.sizeBytes || (precs.length <= 1 ? m.sizeBytes : 0);
        tdSize.textContent = sizeBytes ? formatSize(sizeBytes) : '';
        const tdAct = document.createElement('td');
        tr.append(tdName, tdRt, tdType, tdPrecs, tdSize, tdAct);
        tbody.appendChild(tr);
        if (!p) continue;

        const isExternal = Boolean(variantMeta.external || m.externalModelId);
        const target = isExternal ? (m.externalModelId || m.name) : `${m.name}:${p}`;
        const summary = Object.assign({}, variantMeta.profileSummary || m.profileSummary || {});
        summary.effectiveContextTokens = variantMeta.effectiveContextTokens || m.effectiveContextTokens || null;
        state.installedSummaryById[target] = summary;
        const isLinked = isLlama && !isExternal && variantMeta.managed === false;
        const isLoaded = isLlama && (getCurrentStatus()?.loadedModel === target || isExternal) && getCurrentStatus()?.serverRunning;

        if (isExternal) {
          const extBadge = document.createElement('span');
          extBadge.className = 'badge';
          extBadge.textContent = 'External';
          extBadge.style.marginRight = '6px';
          tdAct.appendChild(extBadge);
        }
        if (isLinked) {
          const linkBadge = document.createElement('span');
          linkBadge.className = 'badge';
          linkBadge.textContent = variantMeta.missingOnDisk ? 'Missing file' : 'Linked';
          linkBadge.style.marginRight = '6px';
          tdAct.appendChild(linkBadge);
        }
        if (isLoaded) {
          const loadBadge = document.createElement('span');
          loadBadge.className = 'badge badge-ok';
          loadBadge.textContent = 'Loaded';
          loadBadge.style.marginRight = '6px';
          tdAct.appendChild(loadBadge);
        }
        if (summary.hasCustom || summary.presetName) {
          const profBadge = document.createElement('span');
          profBadge.className = summary.hasCustom ? 'badge badge-ok' : 'badge';
          profBadge.textContent = summary.hasCustom ? 'Custom Profile' : summary.presetName;
          profBadge.style.marginRight = '6px';
          tdAct.appendChild(profBadge);
        }

        const useBtn = document.createElement('button');
        useBtn.type = 'button';
        useBtn.className = 'btn btn-secondary btn-sm';
        useBtn.textContent = isExternal ? 'Use' : `Use ${p}`;
        useBtn.addEventListener('click', () => {
          modelSelect.value = target;
          localStorage.setItem(modelStorageKey(), target);
          applyModelThinkState(target);
          switchTab('chat');
        });

        tdAct.appendChild(useBtn);

        const profBtn = document.createElement('button');
        profBtn.type = 'button';
        profBtn.className = 'btn btn-secondary btn-sm';
        profBtn.textContent = 'Profile';
        profBtn.style.marginLeft = '6px';
        profBtn.addEventListener('click', () => void openProfileEditor(target));
        tdAct.appendChild(profBtn);

        if (!isExternal) {
          const delBtn = document.createElement('button');
          delBtn.type = 'button';
          delBtn.className = 'btn btn-danger btn-sm';
          delBtn.textContent = isLinked ? `Unlink ${p}` : `Delete ${p}`;
          delBtn.style.marginLeft = '6px';
          delBtn.addEventListener('click', async () => {
            const promptMsg = isLinked
              ? `Unlink local GGUF '${target}'? Source files on disk will NOT be deleted.`
              : `Delete '${target}' from local model cache?`;
            if (!window.confirm(promptMsg)) return;
            try {
              await apiJson('/api/models/remove', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ target, allowWholeModel: false }),
              });
              await refreshStatusAndInstalled();
            } catch (err) {
              window.alert(err.message);
            }
          });
          tdAct.appendChild(delBtn);
        }
      }
    }
    table.appendChild(tbody);
    installedList.appendChild(table);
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

  async function inspectHfRepo(repoId) {
    hfInspectWrap.classList.remove('hidden');
    hfInspectTitle.textContent = `Inspecting ${repoId}…`;
    hfInspectNote.textContent = '';
    hfVariantsTable.innerHTML = '';
    try {
      const data = await apiJson(`/api/models/hf/inspect?repo=${encodeURIComponent(repoId)}`);
      hfInspectTitle.textContent = `${data.repo}${data.isVlm ? ' (Vision-Language)' : ''}`;
      hfInspectNote.textContent = data.gated
        ? 'Gated repository: ensure license is accepted on Hugging Face and credentials are configured (`hf auth login` / HF_TOKEN).'
        : (data.runtimeAdvisorNote || 'Compatibility and conservative memory fit are shown separately below.');

      const table = document.createElement('table');
      table.innerHTML = '<thead><tr><th>Quant</th><th>Files / Size</th><th>Compatibility</th><th>Memory Estimate</th><th>Coding Fit</th><th>Action</th></tr></thead>';
      const tbody = document.createElement('tbody');

      for (const v of data.variants || []) {
        const tr = document.createElement('tr');
        const tdQ = document.createElement('td');
        tdQ.textContent = v.precision;

        const tdS = document.createElement('td');
        const extra = [];
        if (v.isSplit) extra.push(`${v.splitCount} split shards`);
        if (v.projectorBytes > 0) extra.push('+ projector');
        tdS.textContent = `${formatSize(v.totalBytes)}${extra.length ? ` (${extra.join(', ')})` : ''}`;

        const tdC = document.createElement('td');
        const cb = document.createElement('span');
        cb.className = badgeClass(v.compatibility?.status);
        cb.textContent = v.compatibility?.label || '';
        if (v.recommended) cb.textContent = `Suggested · ${cb.textContent}`;
        tdC.appendChild(cb);

        const tdM = document.createElement('td');
        const mb = document.createElement('span');
        mb.className = badgeClass(v.memoryFit?.tier);
        mb.textContent = v.memoryFit?.label || '';
        tdM.appendChild(mb);

        const tdCF = document.createElement('td');
        const cfb = document.createElement('span');
        cfb.className = badgeClass(v.codingFit?.tier);
        cfb.textContent = v.codingFit?.label || '';
        tdCF.appendChild(cfb);

        const tdA = document.createElement('td');
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn btn-primary btn-sm';
        btn.textContent = `Download ${v.precision}`;
        btn.addEventListener('click', () => {
          void startPull({
            model: data.repo,
            precision: v.precision,
            modelHub: 'hf',
            expectedBytes: v.totalBytes || 0,
          });
        });
        tdA.appendChild(btn);

        tr.append(tdQ, tdS, tdC, tdM, tdCF, tdA);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      hfVariantsTable.appendChild(table);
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
          if (onDone) await onDone();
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
    renderInstalledTable,
    loadAihubList,
    inspectHfRepo,
    startPull,
  };
}
