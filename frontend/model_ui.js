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
    const hfInspectSummary = document.getElementById('hfInspectSummary');
    hfInspectWrap.classList.remove('hidden');
    hfInspectTitle.textContent = `Inspecting ${repoId}…`;
    if (hfInspectSummary) hfInspectSummary.textContent = '';
    hfInspectNote.textContent = '';
    hfVariantsTable.innerHTML = '';
    try {
      const data = await apiJson(`/api/models/hf/inspect?repo=${encodeURIComponent(repoId)}`);
      const variants = data.variants || [];
      const tags = [];
      if (data.isVlm) tags.push('Vision');
      if (data.isMoe) tags.push('MoE');
      if (data.gated) tags.push('Gated');
      hfInspectTitle.textContent = `${data.repo}${tags.length ? ` · ${tags.join(' · ')}` : ''}`;
      const best = variants.find((v) => v.recommended) || variants[0] || null;
      if (hfInspectSummary) {
        hfInspectSummary.textContent = best
          ? `${variants.length} quants · Best: ${best.precision} (${formatSize(best.totalBytes)})`
          : `${variants.length} quants`;
      }
      hfInspectNote.textContent = data.gated
        ? 'Gated repository: accept the license on Hugging Face and configure `hf auth login` / HF_TOKEN.'
        : '';

      if (!variants.length) return;

      let selected = best;
      const availableDrafters = data.drafters || [];
      let selectedDrafter = availableDrafters[0] || null;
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

      const renderDetail = () => {
        detailEl.innerHTML = '';
        if (!selected) return;
        const mf = selected.memoryFit || {};
        const mb = mf.memoryBreakdown || {};
        const drafterMem = selectedDrafter ? Number(selectedDrafter.memoryBytes || 0) : 0;
        const vramUsed = Number(mb.vramBytes || 0) + (data.runtime === 'llama-cuda' ? drafterMem : 0);
        const ramUsed = Number(mb.ramBytes || 0) + (data.runtime !== 'llama-cuda' ? drafterMem : 0);
        const vramBudget = Number(mb.vramBudgetBytes || mf.availVramBytes || 0);
        const totalScale = Math.max(vramBudget, vramUsed + ramUsed, 1);
        const vramPct = Math.min(100, Math.round((vramUsed / totalScale) * 100));
        const ramPct = Math.min(100 - vramPct, Math.round((ramUsed / totalScale) * 100));

        const top = document.createElement('div');
        top.className = 'hf-detail-head';
        const title = document.createElement('strong');
        title.textContent = `How ${selected.precision} runs on your machine`;
        const fitPill = document.createElement('span');
        fitPill.className = badgeClass(mf.tier);
        fitPill.textContent = mf.label || 'Unknown';
        top.append(title, fitPill);
        detailEl.appendChild(top);

        const barTrack = document.createElement('div');
        barTrack.className = 'hf-mem-track';
        if (vramPct > 0) {
          const vramSeg = document.createElement('div');
          vramSeg.className = 'hf-mem-vram';
          vramSeg.style.width = `${vramPct}%`;
          barTrack.appendChild(vramSeg);
        }
        if (ramPct > 0) {
          const ramSeg = document.createElement('div');
          ramSeg.className = 'hf-mem-ram';
          ramSeg.style.width = `${ramPct}%`;
          barTrack.appendChild(ramSeg);
        }
        detailEl.appendChild(barTrack);

        const legend = document.createElement('div');
        legend.className = 'hf-mem-legend';
        const parts = [];
        if (vramUsed > 0) {
          const dNote = drafterMem > 0 && data.runtime === 'llama-cuda' ? ` (incl. ${formatSize(drafterMem)} drafter)` : '';
          parts.push(`<span class="hf-dot hf-dot-vram"></span>${formatSize(vramUsed)} GPU VRAM${dNote}`);
        }
        if (ramUsed > 0) parts.push(`<span class="hf-dot hf-dot-ram"></span>${formatSize(ramUsed)} System RAM${mb.isMoe ? ' (MoE experts)' : ''}`);
        if (vramBudget > vramUsed) parts.push(`${formatSize(vramBudget - vramUsed)} free VRAM margin`);
        legend.innerHTML = parts.join(' · ');
        detailEl.appendChild(legend);

        const metaRow = document.createElement('div');
        metaRow.className = 'hf-detail-meta';
        const ctxChip = document.createElement('span');
        ctxChip.className = 'badge';
        ctxChip.textContent = `Context: Auto (${fmtCtx(mf.recommendedContext)})`;
        const codeChip = document.createElement('span');
        codeChip.className = badgeClass(selected.codingFit?.tier);
        codeChip.textContent = `Coding: ${selected.codingFit?.label || 'Unknown'}`;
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
        detailEl.appendChild(metaRow);

        if (availableDrafters.length) {
          const dWrap = document.createElement('div');
          dWrap.className = 'hf-drafter-box';
          const dTitle = document.createElement('div');
          dTitle.className = 'subtitle';
          dTitle.textContent = 'Speculative drafter (optional speedup):';
          dWrap.appendChild(dTitle);

          const opts = [...availableDrafters, null];
          for (const d of opts) {
            const label = document.createElement('label');
            label.className = `hf-drafter-opt${selectedDrafter === d ? ' active' : ''}`;
            const radio = document.createElement('input');
            radio.type = 'radio';
            radio.name = 'hfInspectDrafter';
            radio.checked = selectedDrafter === d;
            radio.addEventListener('change', () => {
              selectedDrafter = d;
              renderDetail();
            });
            const text = document.createElement('span');
            text.textContent = d
              ? `${d.method} · ${formatSize(d.sizeBytes)}${d.installed ? ' (Installed)' : ''} — ${d.repo}`
              : 'No drafter (standard generation)';
            label.append(radio, text);
            dWrap.appendChild(label);
          }
          detailEl.appendChild(dWrap);
        }

        const actionRow = document.createElement('div');
        actionRow.className = 'hf-detail-actions';
        const info = document.createElement('span');
        info.className = 'subtitle';
        const infoParts = [];
        if (selected.isSplit) infoParts.push(`${selected.splitCount} split shards`);
        if (selected.projectorBytes > 0) infoParts.push(`Includes ${formatSize(selected.projectorBytes)} vision projector`);
        info.textContent = infoParts.join(' · ');

        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn btn-primary';
        const needsDrafterDl = selectedDrafter && !selectedDrafter.installed;
        const dlBytes = Number(selected.totalBytes || 0) + (needsDrafterDl ? Number(selectedDrafter.sizeBytes || 0) : 0);
        btn.textContent = needsDrafterDl
          ? `Download ${selected.precision} + ${selectedDrafter.method} (${formatSize(dlBytes)})`
          : `Download ${selected.precision} (${formatSize(dlBytes)})`;
        btn.addEventListener('click', () => {
          const pullModel = () => startPull({
            model: data.repo,
            precision: selected.precision,
            modelHub: 'hf',
            expectedBytes: selected.totalBytes || 0,
          });
          if (needsDrafterDl) {
            void startPull(
              { id: selectedDrafter.id },
              '/api/drafters/download',
              pullModel,
            );
          } else {
            void pullModel();
          }
        });
        actionRow.append(info, btn);
        detailEl.appendChild(actionRow);

        if (data.runtimeAdvisorNote) {
          const adv = document.createElement('details');
          adv.className = 'hf-advisor-details';
          adv.innerHTML = `<summary>How estimates are calculated</summary><p class="subtitle"></p>`;
          adv.querySelector('p').textContent = data.runtimeAdvisorNote;
          detailEl.appendChild(adv);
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
          const fitPill = document.createElement('span');
          fitPill.className = badgeClass(v.memoryFit?.tier);
          fitPill.textContent = v.memoryFit?.offloadMode === 'full_gpu'
            ? `GPU · ${fmtCtx(v.memoryFit?.recommendedContext)}`
            : (v.memoryFit?.memoryBreakdown?.isMoe && v.memoryFit?.tier === 'tight'
              ? `GPU + MoE RAM · ${fmtCtx(v.memoryFit?.recommendedContext)}`
              : (v.memoryFit?.tier === 'exceeds' ? 'Too big' : (v.codingFit?.label || v.memoryFit?.tier || '')));
          left.appendChild(fitPill);

          const right = document.createElement('span');
          right.className = 'hf-quant-right';
          right.textContent = formatSize(v.totalBytes);

          row.append(left, right);
          row.addEventListener('click', () => {
            selected = v;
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
