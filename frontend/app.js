import { createChatUi } from './chat_ui.js';
import { createSearchUi } from './search_ui.js';
import { createModelUi } from './model_ui.js';
import { createLaunchUi } from './launch_ui.js';
import { formatStatsText, renderFormattedText, renderMessageSteps, renderSources } from './message_rendering.js';

(() => {
  const BOOT = window.__GENIE_CHAT_X__ || {};
  const TOKEN = BOOT.token || '';
  const MODEL_KEY = 'genie_chat_x.model.v1';
  const SEARCH_KEY = 'genie_chat_x.search.v1';
  const THINK_KEY = 'genie_chat_x.think.v1';
  const SIDEBAR_KEY = 'genie_chat_x.sidebar.v1';

  const toggleSidebarBtn = document.getElementById('toggleSidebarBtn');
  const statusDot = document.getElementById('statusDot');
  const statusText = document.getElementById('statusText');
  const startGeniexBtn = document.getElementById('startGeniexBtn');
  const serverLabel = document.getElementById('serverLabel');
  const runtimeSelect = document.getElementById('runtimeSelect');
  const tabChat = document.getElementById('tabChat');
  const tabModels = document.getElementById('tabModels');
  const tabSearch = document.getElementById('tabSearch');
  const tabAppearance = document.getElementById('tabAppearance');
  const settingsBtn = document.getElementById('settingsBtn');
  const shell = document.getElementById('shell');
  const chatNav = document.getElementById('chatNav');
  const settingsNav = document.getElementById('settingsNav');
  const chatTools = document.getElementById('chatTools');
  const appearanceView = document.getElementById('appearanceView');
  const chatView = document.getElementById('chatView');
  const modelsView = document.getElementById('modelsView');
  const searchView = document.getElementById('searchView');
  const modelSelect = document.getElementById('modelSelect');
  const webSearchToggle = document.getElementById('webSearchToggle');
  const searchProviderSelect = document.getElementById('searchProviderSelect');
  const thinkToggle = document.getElementById('thinkToggle');
  const quitAppBtn = document.getElementById('quitAppBtn');

  const newChatBtn = document.getElementById('newChatBtn');
  const sidebar = document.getElementById('sidebar');
  const convSearchInput = document.getElementById('convSearchInput');
  const convList = document.getElementById('convList');
  const dropTarget = document.getElementById('dropTarget');
  const dropOverlay = document.getElementById('dropOverlay');
  const messagesEl = document.getElementById('messages');
  const jumpBottomBtn = document.getElementById('jumpBottomBtn');
  const emptyStateEl = document.getElementById('emptyState');
  const emptyReady = document.getElementById('emptyReady');
  const emptyNoModel = document.getElementById('emptyNoModel');
  const getModelBtn = document.getElementById('getModelBtn');
  const noticeBanner = document.getElementById('noticeBanner');
  const noticeText = document.getElementById('noticeText');
  const noticeActionBtn = document.getElementById('noticeActionBtn');
  const continueNoSearchBtn = document.getElementById('continueNoSearchBtn');

  const attachmentsBar = document.getElementById('attachmentsBar');
  const quickActions = document.getElementById('quickActions');
  const contextMeter = document.getElementById('contextMeter');
  const exportChatBtn = document.getElementById('exportChatBtn');
  const fileInput = document.getElementById('fileInput');
  const attachBtn = document.getElementById('attachBtn');
  const chatForm = document.getElementById('chatForm');
  const promptInput = document.getElementById('promptInput');
  const retryBtn = document.getElementById('retryBtn');
  const sendBtn = document.getElementById('sendBtn');
  const stopBtn = document.getElementById('stopBtn');

  const hostStatsText = document.getElementById('hostStatsText');
  const refreshModelsBtn = document.getElementById('refreshModelsBtn');
  const pullBanner = document.getElementById('pullBanner');
  const pullTitle = document.getElementById('pullTitle');
  const pullPct = document.getElementById('pullPct');
  const pullBar = document.getElementById('pullBar');
  const pullMsg = document.getElementById('pullMsg');
  const installedHeading = document.getElementById('installedHeading');
  const useBuiltinPresetsToggle = document.getElementById('useBuiltinPresetsToggle');
  const installedList = document.getElementById('installedList');
  const profileEditorCard = document.getElementById('profileEditorCard');
  const profileEditorTitle = document.getElementById('profileEditorTitle');
  const profileEditorMeta = document.getElementById('profileEditorMeta');
  const closeProfileBtn = document.getElementById('closeProfileBtn');
  const profileEditorForm = document.getElementById('profileEditorForm');
  const profScopeSelect = document.getElementById('profScopeSelect');
  const profPresetInfo = document.getElementById('profPresetInfo');
  const profSystemPrompt = document.getElementById('profSystemPrompt');
  const profContextSize = document.getElementById('profContextSize');
  const profMaxTokens = document.getElementById('profMaxTokens');
  const profTemperature = document.getElementById('profTemperature');
  const profTopP = document.getElementById('profTopP');
  const profTopK = document.getElementById('profTopK');
  const profMinP = document.getElementById('profMinP');
  const profRepeatPenalty = document.getElementById('profRepeatPenalty');
  const profPresencePenalty = document.getElementById('profPresencePenalty');
  const profThinkSupported = document.getElementById('profThinkSupported');
  const profThinkDefault = document.getElementById('profThinkDefault');
  const profReasoningBudgetField = document.getElementById('profReasoningBudgetField');
  const profReasoningBudget = document.getElementById('profReasoningBudget');
  const profGpuLayersField = document.getElementById('profGpuLayersField');
  const profGpuLayers = document.getElementById('profGpuLayers');
  const profFlashAttnField = document.getElementById('profFlashAttnField');
  const profFlashAttn = document.getElementById('profFlashAttn');
  const profKvKField = document.getElementById('profKvKField');
  const profKvK = document.getElementById('profKvK');
  const profKvVField = document.getElementById('profKvVField');
  const profKvV = document.getElementById('profKvV');
  const saveProfileBtn = document.getElementById('saveProfileBtn');
  const resetVariantProfileBtn = document.getElementById('resetVariantProfileBtn');
  const resetModelProfileBtn = document.getElementById('resetModelProfileBtn');
  const profileSaveStatus = document.getElementById('profileSaveStatus');
  const envDetails = document.getElementById('envDetails');
  const envSummaryBadge = document.getElementById('envSummaryBadge');
  const envContent = document.getElementById('envContent');
  const runtimeConfigForm = document.getElementById('runtimeConfigForm');
  const cfgLlamaPathField = document.getElementById('cfgLlamaPathField');
  const cfgLlamaPath = document.getElementById('cfgLlamaPath');
  const cfgContextSize = document.getElementById('cfgContextSize');
  const cfgKeepAliveField = document.getElementById('cfgKeepAliveField');
  const cfgKeepAlive = document.getElementById('cfgKeepAlive');
  const saveRuntimeCfgBtn = document.getElementById('saveRuntimeCfgBtn');
  const rescanEnvBtn = document.getElementById('rescanEnvBtn');
  const runtimeCfgStatus = document.getElementById('runtimeCfgStatus');

  const hubAihubBtn = document.getElementById('hubAihubBtn');
  const hubHfBtn = document.getElementById('hubHfBtn');
  const hubLocalBtn = document.getElementById('hubLocalBtn');
  const panelAihub = document.getElementById('panelAihub');
  const panelHf = document.getElementById('panelHf');
  const panelLocal = document.getElementById('panelLocal');
  const aihubAllToggle = document.getElementById('aihubAllToggle');
  const aihubList = document.getElementById('aihubList');
  const hfSearchForm = document.getElementById('hfSearchForm');
  const hfQueryInput = document.getElementById('hfQueryInput');
  const hfSortSelect = document.getElementById('hfSortSelect');
  const hfFamiliesBar = document.getElementById('hfFamiliesBar');
  const hfSearchStatus = document.getElementById('hfSearchStatus');
  const hfExploreSplit = document.getElementById('hfExploreSplit');
  const hfResults = document.getElementById('hfResults');
  const hfInspectWrap = document.getElementById('hfInspectWrap');
  const hfInspectTitle = document.getElementById('hfInspectTitle');
  const hfInspectNote = document.getElementById('hfInspectNote');
  const hfVariantsTable = document.getElementById('hfVariantsTable');
  const modelsTabLibrary = document.getElementById('modelsTabLibrary');
  const modelsTabExplore = document.getElementById('modelsTabExplore');
  const modelsTabSetup = document.getElementById('modelsTabSetup');
  const modelsLibraryPane = document.getElementById('modelsLibraryPane');
  const modelsExplorePane = document.getElementById('modelsExplorePane');
  const modelsSetupPane = document.getElementById('modelsSetupPane');
  const libraryExploreBtn = document.getElementById('libraryExploreBtn');
  const localImportHint = document.getElementById('localImportHint');
  const localImportForm = document.getElementById('localImportForm');
  const localNameInput = document.getElementById('localNameInput');
  const localPathInput = document.getElementById('localPathInput');
  const localTypeSelect = document.getElementById('localTypeSelect');
  const localSubmitBtn = document.getElementById('localSubmitBtn');

  const searchConfigForm = document.getElementById('searchConfigForm');
  const cfgDefaultProvider = document.getElementById('cfgDefaultProvider');
  const cfgMaxResults = document.getElementById('cfgMaxResults');
  const cfgIncludeWiki = document.getElementById('cfgIncludeWiki');
  const cfgSearxngUrl = document.getElementById('cfgSearxngUrl');
  const cfgTavilyUrl = document.getElementById('cfgTavilyUrl');
  const cfgTavilyKey = document.getElementById('cfgTavilyKey');
  const clearTavilyKeyBtn = document.getElementById('clearTavilyKeyBtn');
  const searchSaveStatus = document.getElementById('searchSaveStatus');
  const searchTestForm = document.getElementById('searchTestForm');
  const searchTestQuery = document.getElementById('searchTestQuery');
  const searchTestProvider = document.getElementById('searchTestProvider');
  const searchTestOutput = document.getElementById('searchTestOutput');

  let conversations = [];
  let activeConvId = null;
  let activeMessages = [];
  let attachments = [];
  let abortController = null;
  let dragDepth = 0;
  let pendingRetryPrompt = null;
  let pendingNoticeAction = null;
  let currentStatus = null;
  let currentHubTab = 'hf';
  let currentModelsView = 'library';
  let hfLoadedOnce = false;
  let hfSelectedFamily = '';
  let hfSearchRequest = 0;
  const sessionThinkManualByModel = {};
  const modelUiState = {
    activePullTimer: null,
    installedSummaryById: {},
    editingProfileTarget: null,
    selectedModelTarget: null,
    editingResolved: null,
  };
  const modelUi = createModelUi({
    apiJson,
    getCurrentStatus: () => currentStatus,
    refreshStatusAndInstalled,
    formatSize,
    modelStorageKey,
    switchTab,
    sessionThinkManualByModel,
    thinkToggle,
    THINK_KEY,
    state: modelUiState,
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
  });
  const {
    badgeClass,
    applyModelThinkState,
    openProfileEditor,
    populateProfileFormFromResolved,
    renderProfileInputsForScope,
    renderInstalledTable,
    loadAihubList,
    inspectHfRepo,
    startPull,
  } = modelUi;

  async function apiFetch(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (TOKEN) headers.set('X-Session-Token', TOKEN);
    return fetch(path, { ...options, headers });
  }

  async function apiJson(path, options = {}) {
    const res = await apiFetch(path, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function modelStorageKey() {
    const rt = currentStatus?.activeRuntime || 'geniex';
    return `${MODEL_KEY}.${rt}`;
  }

  function showNotice(message, allowContinueNoSearch = false, retryPayload = null, actionBtn = null) {
    if (!message) {
      noticeBanner.classList.add('hidden');
      continueNoSearchBtn.classList.add('hidden');
      noticeActionBtn.classList.add('hidden');
      noticeText.textContent = '';
      pendingRetryPrompt = null;
      pendingNoticeAction = null;
      return;
    }
    noticeText.textContent = message;
    noticeBanner.classList.remove('hidden');
    if (allowContinueNoSearch && retryPayload) {
      pendingRetryPrompt = retryPayload;
      continueNoSearchBtn.classList.remove('hidden');
    } else {
      pendingRetryPrompt = null;
      continueNoSearchBtn.classList.add('hidden');
    }
    if (actionBtn && typeof actionBtn.onClick === 'function') {
      noticeActionBtn.textContent = actionBtn.label || 'Fix';
      pendingNoticeAction = actionBtn.onClick;
      noticeActionBtn.classList.remove('hidden');
    } else {
      pendingNoticeAction = null;
      noticeActionBtn.classList.add('hidden');
    }
  }

  function formatGiB(bytes) {
    if (!bytes && bytes !== 0) return '?';
    return `${(bytes / (1024 ** 3)).toFixed(1)} GiB`;
  }

  function formatSize(bytes) {
    if (!bytes) return '0 B';
    if (bytes >= 1024 ** 3) return `${(bytes / (1024 ** 3)).toFixed(2)} GiB`;
    return `${Math.round(bytes / (1024 ** 2))} MiB`;
  }

  async function copyTextWithFeedback(text, btn) {
    const val = String(text || '');
    if (!val) return;
    let copied = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(val);
        copied = true;
      } catch {
        copied = false;
      }
    }
    if (!copied) {
      const ta = document.createElement('textarea');
      ta.value = val;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        copied = document.execCommand('copy');
      } catch {
        copied = false;
      }
      ta.remove();
    }
    if (copied && btn) {
      const prev = btn.textContent;
      btn.textContent = 'Copied';
      window.setTimeout(() => {
        if (btn.textContent === 'Copied') btn.textContent = prev;
      }, 1500);
    }
  }

  function isMessagesNearBottom(threshold = 90) {
    return (messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight) <= threshold;
  }

  function syncJumpBottomBtn() {
    if (!jumpBottomBtn) return;
    const hasOverflow = messagesEl.scrollHeight > messagesEl.clientHeight + 40;
    const shouldShow = hasOverflow && activeMessages.length > 0 && !isMessagesNearBottom();
    jumpBottomBtn.classList.toggle('hidden', !shouldShow);
  }

  function createMessageNode(msg) {
    const article = document.createElement('article');
    article.className = `msg ${msg.role === 'user' ? 'msg-user' : 'msg-assistant'}`;

    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    const metaLabel = document.createElement('span');
    metaLabel.textContent = msg.role === 'user' ? 'You' : (msg.model || 'GenieX');
    meta.appendChild(metaLabel);
    if (msg.role === 'user') {
      const editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'btn-copy-inline';
      editBtn.title = 'Edit and resend';
      editBtn.textContent = 'Edit';
      editBtn.addEventListener('click', () => {
        if (abortController || article.querySelector('.edit-prompt-wrap')) return;
        const msgIdx = activeMessages.indexOf(msg);
        if (msgIdx < 0) return;
        article._body.classList.add('hidden');
        editBtn.classList.add('hidden');
        const wrap = document.createElement('div');
        wrap.className = 'edit-prompt-wrap';
        const ta = document.createElement('textarea');
        ta.className = 'edit-prompt-input';
        ta.rows = 3;
        ta.value = msg.content || '';
        const btnRow = document.createElement('div');
        btnRow.className = 'inline-row';
        const saveBtn = document.createElement('button');
        saveBtn.type = 'button';
        saveBtn.className = 'btn btn-primary btn-xs';
        saveBtn.textContent = 'Save & Resend';
        const cancelBtn = document.createElement('button');
        cancelBtn.type = 'button';
        cancelBtn.className = 'btn btn-secondary btn-xs';
        cancelBtn.textContent = 'Cancel';

        const closeEditor = () => {
          wrap.remove();
          article._body.classList.remove('hidden');
          editBtn.classList.remove('hidden');
        };
        const submitEdit = () => {
          const edited = ta.value.trim();
          const attPayloads = Array.isArray(msg.attachmentPayloads) ? msg.attachmentPayloads : [];
          if (!edited && attPayloads.length === 0) return;
          activeMessages.splice(msgIdx);
          void sendChat({
            promptText: edited || 'Summarize the attached document(s).',
            attachmentsOverride: attPayloads,
          });
        };
        saveBtn.addEventListener('click', submitEdit);
        cancelBtn.addEventListener('click', closeEditor);
        ta.addEventListener('keydown', (ev) => {
          if (ev.key === 'Escape') {
            ev.preventDefault();
            closeEditor();
          } else if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) {
            ev.preventDefault();
            submitEdit();
          }
        });
        btnRow.append(saveBtn, cancelBtn);
        wrap.append(ta, btnRow);
        article._body.after(wrap);
        ta.focus();
      });
      meta.appendChild(editBtn);
    }
    article.appendChild(meta);

    if (Array.isArray(msg.attachments) && msg.attachments.length > 0) {
      const attWrap = document.createElement('div');
      attWrap.className = 'msg-attachments';
      const payloads = Array.isArray(msg.attachmentPayloads) ? msg.attachmentPayloads : [];
      for (const name of msg.attachments) {
        const tag = document.createElement('span');
        tag.className = 'msg-file-tag';
        tag.textContent = name;
        attWrap.appendChild(tag);
      }
      for (const p of payloads) {
        if (p && p.kind === 'image' && typeof p.dataUrl === 'string' && p.dataUrl.startsWith('data:image/')) {
          const img = document.createElement('img');
          img.className = 'msg-thumb';
          img.src = p.dataUrl;
          img.alt = p.filename || 'Attached image';
          attWrap.appendChild(img);
        }
      }
      article.appendChild(attWrap);
    }

    if (msg.role === 'assistant') {
      const stepsWrap = document.createElement('div');
      stepsWrap.className = 'msg-steps hidden';
      article.appendChild(stepsWrap);
      article._stepsWrap = stepsWrap;
      renderMessageSteps(stepsWrap, msg, false);
    }

    const body = document.createElement('div');
    body.className = 'msg-body';
    renderFormattedText(body, msg.content || '', copyTextWithFeedback, msg);
    article.appendChild(body);
    article._body = body;

    if (msg.role === 'assistant') {
      const srcWrap = document.createElement('div');
      srcWrap.className = 'msg-sources hidden';
      article.appendChild(srcWrap);
      article._sourcesWrap = srcWrap;
      renderSources(srcWrap, msg.sources);

      const disc = document.createElement('div');
      disc.className = Array.isArray(msg.disclosures) && msg.disclosures.length
        ? 'msg-disclosure'
        : 'msg-disclosure hidden';
      disc.textContent = (msg.disclosures || []).join(' ');
      article.appendChild(disc);
      article._disclosure = disc;

      const footer = document.createElement('div');
      footer.className = 'msg-footer';

      const statsEl = document.createElement('div');
      const statsText = formatStatsText(msg.stats);
      statsEl.className = statsText ? 'msg-stats' : 'msg-stats hidden';
      statsEl.textContent = statsText;
      article._statsEl = statsEl;

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = msg.content && !msg._streaming ? 'btn-copy-inline' : 'btn-copy-inline hidden';
      copyBtn.title = 'Copy reply';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', () => {
        void copyTextWithFeedback(msg.content || '', copyBtn);
      });
      article._copyBtn = copyBtn;

      footer.append(copyBtn, statsEl);
      article.appendChild(footer);

      const searchAnywayRow = document.createElement('div');
      const showSearchAnyway = Boolean(
        msg.webSearchOffered
        && msg.usedWebSearch === false
        && !msg.error
        && !msg._streaming,
      );
      searchAnywayRow.className = showSearchAnyway ? 'search-anyway-row' : 'search-anyway-row hidden';
      const hint = document.createElement('span');
      hint.textContent = 'Answered without searching.';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-secondary btn-xs';
      btn.textContent = 'Search anyway';
      btn.addEventListener('click', () => {
        if (abortController) return;
        const msgIdx = activeMessages.indexOf(msg);
        if (msgIdx < 1) return;
        const prevUser = activeMessages[msgIdx - 1];
        if (!prevUser || prevUser.role !== 'user') return;
        activeMessages.splice(msgIdx);
        void sendChat({
          promptText: prevUser.content,
          attachmentsOverride: prevUser.attachmentPayloads || [],
          forceSearch: true,
          isRetry: true,
        });
      });
      searchAnywayRow.append(hint, btn);
      article.appendChild(searchAnywayRow);
      article._searchAnywayRow = searchAnywayRow;
    }

    return article;
  }

  function renderMessages() {
    messagesEl.querySelectorAll('.msg').forEach((n) => n.remove());
    if (activeMessages.length === 0) {
      emptyStateEl.classList.remove('hidden');
    } else {
      emptyStateEl.classList.add('hidden');
      for (const m of activeMessages) {
        messagesEl.appendChild(createMessageNode(m));
      }
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
    const canRetry = !abortController && activeMessages.some((m) => m.role === 'user');
    retryBtn.classList.toggle('hidden', !canRetry);
    syncJumpBottomBtn();
    updateContextMeter();
  }

  function updateContextMeter() {
    if (exportChatBtn) {
      exportChatBtn.classList.toggle('hidden', activeMessages.length === 0);
    }
    if (!contextMeter) return;
    if (!modelSelect.value && activeMessages.length === 0 && attachments.length === 0 && !promptInput.value) {
      contextMeter.textContent = '';
      contextMeter.className = 'ctx-meter';
      return;
    }
    let used = 0;
    // Start from the model's own count for the last reply (system prompt, search results and thinking
    // included), then estimate only what came after it.
    let from = 0;
    for (let i = activeMessages.length - 1; i >= 0; i--) {
      const s = activeMessages[i].role === 'assistant' ? activeMessages[i].stats : null;
      if (s && typeof s.promptTokens === 'number' && s.promptTokens > 0) {
        used = s.promptTokens + (typeof s.completionTokens === 'number' ? s.completionTokens : 0);
        from = i + 1;
        break;
      }
    }
    for (const m of activeMessages.slice(from)) {
      used += 8 + Math.ceil(String(m.content || '').length / 3.5);
      for (const a of (m.attachmentPayloads || [])) {
        used += a && a.kind === 'image' ? 512 : Math.ceil(String(a?.text || '').length / 3.5);
      }
    }
    for (const a of attachments) {
      used += a && a.kind === 'image' ? 512 : Math.ceil(String(a?.text || '').length / 3.5);
    }
    used += Math.ceil((promptInput.value || '').length / 3.5);

    const summary = (modelSelect.value && modelUiState.installedSummaryById[modelSelect.value]) || {};
    const limit = Number(summary.effectiveContextTokens)
      || Number(currentStatus?.runtimeConfig?.contextSize)
      || Number(currentStatus?.recommendation?.recommendedContext)
      || 8192;
    const pct = Math.min(999, Math.round((used / Math.max(1024, limit)) * 100));
    const fmtK = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));
    contextMeter.textContent = `Context: ~${fmtK(used)} / ${fmtK(limit)} (${pct}%)`;
    contextMeter.className = pct >= 92 ? 'ctx-meter err' : (pct >= 75 ? 'ctx-meter warn' : 'ctx-meter');
  }

  function exportActiveConversationMarkdown() {
    if (activeMessages.length === 0) return;
    const conv = conversations.find((c) => c.id === activeConvId);
    const title = (conv && conv.title) || 'GenieChatX Export';
    const lines = [`# ${title}`, '', `_Model: ${modelSelect.value || conv?.model || 'Local AI'}_`, ''];
    for (const m of activeMessages) {
      lines.push(`## ${m.role === 'user' ? 'You' : (m.model || 'Assistant')}`, '');
      if (Array.isArray(m.attachments) && m.attachments.length > 0) {
        lines.push(`_Attachments: ${m.attachments.join(', ')}_`, '');
      }
      if (m.reasoning) {
        lines.push('<details><summary>Thinking</summary>', '', m.reasoning, '', '</details>', '');
      }
      lines.push(m.content || '', '');
      if (Array.isArray(m.sources) && m.sources.length > 0) {
        lines.push('**Sources:**');
        m.sources.forEach((s, idx) => {
          lines.push(`- [${s.citationIndex || (idx + 1)}] ${s.title || s.url} (${s.url})`);
        });
        lines.push('');
      }
    }
    const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'chat';
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${slug}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function renderAttachments() {
    attachmentsBar.innerHTML = '';
    if (attachments.length === 0) {
      attachmentsBar.classList.add('hidden');
      quickActions.classList.add('hidden');
      updateContextMeter();
      return;
    }
    attachmentsBar.classList.remove('hidden');
    const hasTextAtt = attachments.some((a) => (a.kind || 'text') !== 'image');
    quickActions.classList.toggle('hidden', !hasTextAtt);

    for (let i = 0; i < attachments.length; i += 1) {
      const a = attachments[i];
      const chip = document.createElement('span');
      chip.className = 'file-chip';
      if (a.kind === 'image' && typeof a.dataUrl === 'string' && a.dataUrl.startsWith('data:image/')) {
        const thumb = document.createElement('img');
        thumb.className = 'chip-thumb';
        thumb.src = a.dataUrl;
        thumb.alt = a.filename || 'image';
        chip.appendChild(thumb);
      }
      const lbl = document.createElement('span');
      if (a.kind === 'image') {
        const kb = Math.max(1, Math.round((a.bytes || 0) / 1024));
        lbl.textContent = `${a.filename} (${kb} KB image)`;
      } else {
        const k = `${Math.max(1, Math.round(a.returnedChars / 100) / 10)}k chars`;
        lbl.textContent = a.truncated ? `${a.filename} (${k}, pre-truncated)` : `${a.filename} (${k})`;
      }
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = '×';
      btn.addEventListener('click', () => {
        attachments.splice(i, 1);
        renderAttachments();
      });
      chip.append(lbl, btn);
      attachmentsBar.appendChild(chip);
    }
    updateContextMeter();
  }

  const icon = (d) => `<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>`;
  const RENAME_ICON = icon('M11 2.5l2.5 2.5L6 12.5l-3.3.8.8-3.3zM9.5 4l2.5 2.5');
  const DELETE_ICON = icon('M2.5 4.5h11M6 4V2.5h4V4M4 4.5l.6 9h6.8l.6-9M6.6 7v4M9.4 7v4');

  function dateGroup(updatedAt, midnight) {
    if (!updatedAt || updatedAt >= midnight) return 'Today';
    if (updatedAt >= midnight - 86400) return 'Yesterday';
    if (updatedAt >= midnight - 6 * 86400) return 'Past week';
    return 'Older';
  }

  function renderConversations() {
    convList.innerHTML = '';
    const filter = (convSearchInput?.value || '').trim().toLowerCase();
    const midnight = new Date().setHours(0, 0, 0, 0) / 1000;
    let lastGroup = '';
    for (const c of conversations) {
      if (filter && !(c.title || 'New Chat').toLowerCase().includes(filter)) continue;
      const group = dateGroup(Number(c.updatedAt) || 0, midnight);
      if (group !== lastGroup) {
        const heading = document.createElement('h2');
        heading.className = 'conv-group';
        heading.textContent = group;
        convList.appendChild(heading);
        lastGroup = group;
      }
      const row = document.createElement('div');
      row.className = `conv-item${c.id === activeConvId ? ' active' : ''}`;
      row.addEventListener('click', () => { void selectConversation(c.id); });

      const title = document.createElement('button');
      title.type = 'button';
      title.className = 'conv-title';
      title.textContent = c.title || 'New Chat';
      title.title = c.title || 'New Chat';

      const actions = document.createElement('div');
      actions.className = 'conv-actions';

      const renameBtn = document.createElement('button');
      renameBtn.type = 'button';
      renameBtn.title = 'Rename';
      renameBtn.setAttribute('aria-label', 'Rename');
      renameBtn.innerHTML = RENAME_ICON;
      renameBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const next = window.prompt('Rename conversation:', c.title || 'New Chat');
        if (next && next.trim()) {
          void apiJson(`/api/conversations/${encodeURIComponent(c.id)}/rename`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ title: next.trim() }),
          }).then(loadConversations).catch((err) => showNotice(err.message));
        }
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.title = 'Delete';
      delBtn.setAttribute('aria-label', 'Delete');
      delBtn.innerHTML = DELETE_ICON;
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (!window.confirm(`Delete "${c.title || 'New Chat'}"?`)) return;
        void apiJson(`/api/conversations/${encodeURIComponent(c.id)}`)
          .then((deletedConversation) => apiJson(
            `/api/conversations/${encodeURIComponent(c.id)}`,
            { method: 'DELETE' },
          ).then(() => deletedConversation))
          .then(async (deletedConversation) => {
            if (activeConvId === c.id) {
              activeConvId = null;
              activeMessages = [];
            }
            await loadConversations();
            showNotice('Conversation deleted.', false, null, {
              label: 'Undo',
              onClick: () => {
                void apiJson('/api/conversations', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({
                    title: deletedConversation.title || 'New Chat',
                    model: deletedConversation.model || '',
                    runtime: deletedConversation.runtime || '',
                  }),
                }).then(async (restored) => {
                  await apiJson(`/api/conversations/${encodeURIComponent(restored.id)}/messages`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                      messages: deletedConversation.messages || [],
                      model: deletedConversation.model || '',
                      runtime: deletedConversation.runtime || '',
                    }),
                  });
                  activeConvId = restored.id;
                  await loadConversations();
                  showNotice('Conversation restored.');
                }).catch((err) => showNotice(err.message));
              },
            });
          })
          .catch((err) => showNotice(err.message));
      });

      actions.append(renameBtn, delBtn);
      row.append(title, actions);
      convList.appendChild(row);
    }
  }

  async function loadConversations() {
    const data = await apiJson('/api/conversations');
    conversations = data.conversations || [];
    if (!activeConvId && conversations.length > 0) {
      await selectConversation(conversations[0].id);
      return;
    }
    if (conversations.length === 0) {
      const created = await apiJson('/api/conversations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: 'New Chat', model: modelSelect.value || '' }),
      });
      activeConvId = created.id;
      activeMessages = [];
      const refreshed = await apiJson('/api/conversations');
      conversations = refreshed.conversations || [];
    }
    renderConversations();
    renderMessages();
  }

  async function selectConversation(convId) {
    const conv = await apiJson(`/api/conversations/${encodeURIComponent(convId)}`);
    activeConvId = conv.id;
    activeMessages = Array.isArray(conv.messages) ? conv.messages : [];
    const hasExactModel = conv.model && [...modelSelect.options].some((o) => o.value === conv.model);
    if (hasExactModel) {
      modelSelect.value = conv.model;
      showNotice('');
    } else if (conv.model) {
      const rtLabel = currentStatus?.runtimeLabel || 'the active runtime';
      if (conv.suggestedReplacement) {
        showNotice(
          `This conversation used "${conv.model}", which is unavailable on ${rtLabel}.`,
          false,
          null,
          {
            label: `Use ${conv.suggestedReplacement}`,
            onClick: () => {
              modelSelect.value = conv.suggestedReplacement;
              localStorage.setItem(modelStorageKey(), conv.suggestedReplacement);
              showNotice('');
            },
          },
        );
      } else {
        showNotice(
          `This conversation used "${conv.model}", which is not installed on ${rtLabel}.`,
          false,
          null,
          {
            label: 'Open model settings',
            onClick: () => switchTab('models'),
          },
        );
      }
    } else {
      showNotice('');
    }
    renderConversations();
    renderMessages();
  }

  async function createNewChat() {
    if (abortController) abortController.abort();
    const created = await apiJson('/api/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: 'New Chat', model: modelSelect.value || '' }),
    });
    activeConvId = created.id;
    activeMessages = [];
    attachments = [];
    renderAttachments();
    showNotice('');
    await loadConversations();
  }

  async function persistActiveMessages(autoTitle, convId, messagesSnapshot) {
    if (!convId) return;
    await apiJson(`/api/conversations/${encodeURIComponent(convId)}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: messagesSnapshot,
        model: modelSelect.value || '',
        autoTitle,
      }),
    });
    const listData = await apiJson('/api/conversations');
    conversations = listData.conversations || [];
    renderConversations();
  }

  function renderEnvironmentCard(env) {
    if (!env) return;
    envContent.innerHTML = '';
    const rec = env.recommendation || {};
    const os = env.os || {};
    const cpu = env.cpu || {};
    const venv = env.python?.venv || {};
    const gpus = Array.isArray(env.gpus) ? env.gpus : [];
    const runtimes = env.runtimes || {};

    const hasWarnings = (rec.warnings || []).length > 0 || venv.status !== 'detected';
    envSummaryBadge.className = hasWarnings ? 'badge badge-warn' : 'badge badge-ok';
    envSummaryBadge.textContent = hasWarnings ? 'Setup / Compatibility Notes' : 'Environment Ready';

    const grid = document.createElement('div');
    grid.className = 'env-grid';

    const addBox = (title, lines) => {
      const box = document.createElement('div');
      box.className = 'env-box';
      const strong = document.createElement('strong');
      strong.textContent = title;
      box.appendChild(strong);
      for (const ln of lines) {
        const span = document.createElement('span');
        span.className = 'subtitle';
        span.textContent = ln;
        box.appendChild(span);
      }
      grid.appendChild(box);
    };

    addBox('Host & Architecture', [
      `${os.osLabel || 'Windows'} (${os.osVersion || ''})`,
      `Native: ${os.nativeArch || '?'} • Process: ${os.processArch || '?'}${os.emulated ? ' (EMULATED)' : ''}`,
      `${cpu.name || 'CPU'} (${cpu.logicalCores || '?'} logical cores)`,
    ]);

    if (gpus.length > 0) {
      addBox('Detected GPUs', gpus.map((g) => {
        const vram = g.totalVramBytes ? formatGiB(g.totalVramBytes) : `VRAM ${g.vramStatus || 'unknown'}`;
        const free = g.freeVramBytes ? ` (free ${formatGiB(g.freeVramBytes)})` : '';
        const extra = [g.driverVersion ? `driver ${g.driverVersion}` : '', g.computeCap ? `CC ${g.computeCap}` : '', g.driverMaxCuda ? `CUDA ${g.driverMaxCuda}` : ''].filter(Boolean).join(', ');
        return `${g.name}: ${vram}${free}${extra ? ` • ${extra}` : ''}`;
      }));
    } else if (os.nativeArch === 'arm64') {
      addBox('Qualcomm Silicon', [
        env.qualcomm?.npuDetected ? 'Hexagon NPU / Snapdragon detected' : 'Qualcomm NPU status unknown',
        env.qualcomm?.cliVersion ? `GenieX CLI ${env.qualcomm.cliVersion}` : 'GenieX CLI not detected',
      ]);
    } else {
      addBox('GPUs', ['No dedicated GPU detected; CPU runtime recommended.']);
    }

    if (os.nativeArch === 'x64' && env.cudaToolkit) {
      const tk = env.cudaToolkit;
      const activeTk = tk.active;
      const allVers = (tk.installations || []).map((i) => `v${i.version}`).join(', ');
      if (activeTk) {
        addBox('CUDA Toolkit', [
          `Active: v${activeTk.version} (${activeTk.path})`,
          `DLL dir: ${activeTk.dllDirs?.[0] || activeTk.path} (${activeTk.onPath ? 'on PATH' : 'not on PATH'})`,
          allVers ? `Installed: ${allVers}` : '',
        ].filter(Boolean));
      } else {
        addBox('CUDA Toolkit', [tk.reason || 'Not detected']);
      }
    }

    addBox('Python & .venv', [
      `backend\\.venv: ${venv.status || 'unknown'}${venv.arch ? ` (${venv.arch}, ${venv.version || ''})` : ''}`,
      venv.missingPackages?.length ? `Missing: ${venv.missingPackages.join(', ')}` : 'Required packages: pypdf, ddgs',
    ]);

    const rtLines = [];
    for (const key of ['geniex', 'llama-cuda', 'llama-opencl', 'llama-cpu', 'llama-vulkan']) {
      const rt = runtimes[key];
      if (!rt) continue;
      if (os.nativeArch === 'x64' && (key === 'geniex' || key === 'llama-opencl')) continue;
      if (os.nativeArch === 'arm64' && key === 'llama-cuda') continue;
      rtLines.push(`${key}: [${rt.status}] ${rt.reason || ''}`);
    }
    addBox('Runtimes', rtLines);
    envContent.appendChild(grid);

    if (Array.isArray(rec.setupSteps) && rec.setupSteps.length > 0) {
      const lbl = document.createElement('strong');
      lbl.textContent = 'Recommended Actions (manual — nothing is auto-installed):';
      envContent.appendChild(lbl);
      const ul = document.createElement('ul');
      ul.className = 'setup-list';
      for (const step of rec.setupSteps) {
        const li = document.createElement('li');
        li.textContent = step;
        ul.appendChild(li);
      }
      envContent.appendChild(ul);
    }

    const isArm64 = os.nativeArch === 'arm64';
    cfgLlamaPathField.classList.toggle('hidden', false);
    cfgKeepAliveField.classList.toggle('hidden', !isArm64);
    document.getElementById('cfgGeniexOptionsField').classList.toggle('hidden', !isArm64);
    runtimeConfigForm.classList.remove('hidden');
  }

  async function loadEnvironment(refresh = false) {
    try {
      const env = await apiJson(`/api/environment${refresh ? '?refresh=1' : ''}`);
      renderEnvironmentCard(env);
    } catch {
      // Non-fatal in UI.
    }
  }

  function applyRuntimeCapabilities(status) {
    const caps = status.capabilities || {};
    const isGeniex = status.activeRuntime === 'geniex';

    hubAihubBtn.classList.toggle('hidden', !caps.supportsAihub);
    if (!caps.supportsAihub && currentHubTab === 'aihub') {
      switchHubTab('hf');
    }

    if (isGeniex) {
      installedHeading.textContent = 'Installed models (Qualcomm GenieX)';
      localImportHint.textContent = 'Copy a local model folder or .zip into GenieX.';
      localSubmitBtn.textContent = 'Import Copy';
      promptInput.placeholder = 'Message GenieX, paste a screenshot, or drop a file';
      quitAppBtn.title = 'Stop app and any owned GenieX server';
    } else {
      installedHeading.textContent = `Installed models (${status.runtimeLabel || 'llama.cpp'})`;
      localImportHint.textContent = 'Link an existing .gguf file or folder in place (no copy; removing never deletes your files).';
      localSubmitBtn.textContent = 'Link Local GGUF';
      promptInput.placeholder = `Message ${status.runtimeLabel || 'llama.cpp'}, paste a screenshot, or drop a file`;
      quitAppBtn.title = 'Stop app and any owned llama serve process';
    }
  }

  async function refreshStatusAndInstalled() {
    try {
      const status = await apiJson('/api/status');
      currentStatus = status;
      const isGeniex = status.activeRuntime === 'geniex';

      runtimeSelect.innerHTML = '';
      for (const rt of status.availableRuntimes || []) {
        const opt = document.createElement('option');
        opt.value = rt.id;
        opt.textContent = rt.usable ? rt.label : `${rt.label} (${rt.status})`;
        runtimeSelect.appendChild(opt);
      }
      if (status.activeRuntime) runtimeSelect.value = status.activeRuntime;
      const showRuntime = Boolean(status.showRuntimeSelector);
      runtimeSelect.classList.toggle('hidden', !showRuntime);
      serverLabel?.classList.toggle('hidden', !showRuntime);

      statusDot.classList.remove('online', 'offline');
      if (status.serverRunning) {
        statusDot.classList.add('online');
        if (status.loadState === 'loading') {
          statusText.textContent = `${status.runtimeLabel} Loading model…`;
        } else {
          const loadedExtra = [
            status.moeSplit
              ? (status.moeCacheMib > 0 ? `MoE ${(status.moeCacheMib / 1024).toFixed(1)}G cache` : 'MoE split')
              : '',
            status.loadedDrafter ? `+${String(status.loadedDrafter).split('/').pop()}` : '',
          ].filter(Boolean).join(', ');
          const loadedDesc = status.loadedModel
            ? `loaded: ${status.loadedModel}${status.loadedDevice ? ` (${status.loadedDevice}${loadedExtra ? `, ${loadedExtra}` : ''})` : ''}`
            : null;
          const detail = loadedDesc || (isGeniex ? (status.cliVersion || 'ready') : 'ready');
          statusText.textContent = `${status.runtimeLabel} Connected (${detail})`;
        }
        startGeniexBtn.classList.add('hidden');
      } else if (status.loadState === 'loading') {
        statusText.textContent = `${status.runtimeLabel} Loading model…`;
        startGeniexBtn.classList.add('hidden');
      } else if (isGeniex) {
        statusDot.classList.add('offline');
        statusText.textContent = status.geniexInstalled ? 'GenieX Offline' : 'GenieX Not Installed';
        startGeniexBtn.textContent = 'Start GenieX';
        startGeniexBtn.classList.toggle('hidden', !status.geniexInstalled);
      } else {
        const rtReady = status.runtimeStatus === 'detected';
        if (rtReady) {
          statusDot.classList.add('online');
          statusText.textContent = `${status.runtimeLabel} Ready (loads on chat)`;
        } else if (
          status.activeRuntime === 'llama-cuda'
          && status.runtimeStatus === 'missing'
          && status.binaryMissing
          && status.cudaToolkit?.status === 'detected'
        ) {
          statusDot.classList.add('offline');
          const ver = status.cudaToolkit.active?.version || '';
          statusText.textContent = `CUDA ${ver} detected · llama binary not found`;
          if (noticeBanner.classList.contains('hidden')) {
            showNotice(
              `CUDA Toolkit v${ver} is detected, but llama.exe was not found. Install via \`irm https://llama.app/install.ps1 | iex\` or set Custom llama.exe Path in Settings → Models.`,
              false,
              null,
              { label: 'Open model settings', onClick: () => switchTab('models') },
            );
          }
        } else {
          statusDot.classList.add('offline');
          statusText.textContent = `${status.runtimeLabel} (${status.runtimeStatus || 'setup needed'})`;
        }
        startGeniexBtn.classList.add('hidden');
      }

      statusText.title = statusText.textContent;
      statusDot.title = statusText.textContent; // narrow windows show only the dot

      const statParts = [];
      if (status.gpu && status.activeRuntime === 'llama-cuda') {
        const vTotal = formatGiB(status.gpu.totalVramBytes);
        const vFree = status.gpu.freeVramBytes != null ? `free ${formatGiB(status.gpu.freeVramBytes)} / ` : '';
        statParts.push(`GPU: ${status.gpu.name} (${vFree}${vTotal} VRAM)`);
      }
      if (status.memory) {
        statParts.push(`RAM: ${formatGiB(status.memory.availBytes)} / ${formatGiB(status.memory.totalBytes)}`);
      }
      if (status.disk) {
        statParts.push(`Free Disk: ${formatGiB(status.disk.freeBytes)}`);
      }
      hostStatsText.textContent = statParts.join(' • ');

      if (status.runtimeConfig) {
        cfgLlamaPath.value = status.runtimeConfig.llamaServerPath || '';
        cfgContextSize.value = status.runtimeConfig.contextSize ? String(status.runtimeConfig.contextSize) : '';
        document.getElementById('cfgGeniexOptions').value = status.runtimeConfig.geniexOptions || '';
        cfgKeepAlive.value = status.runtimeConfig.keepAliveSeconds ? String(status.runtimeConfig.keepAliveSeconds) : '900';
      }

      if (status.setupRequired) {
        envDetails.open = true;
      }

      applyRuntimeCapabilities(status);

      const instData = await apiJson('/api/models/installed');
      const installed = instData.models || [];
      renderInstalledTable(installed);

      const choices = [];
      for (const m of installed) {
        if (m.externalModelId) {
          choices.push(m.externalModelId);
          continue;
        }
        const precs = Array.isArray(m.precisions) && m.precisions.length ? m.precisions : [''];
        for (const p of precs) {
          choices.push(p ? `${m.name}:${p}` : m.name);
        }
      }

      const savedModel = localStorage.getItem(modelStorageKey()) || localStorage.getItem(MODEL_KEY);
      modelSelect.innerHTML = '';
      if (choices.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'No installed models (see Settings → Models)';
        modelSelect.appendChild(opt);
        modelSelect.disabled = true;
      } else {
        for (const id of choices) {
          const opt = document.createElement('option');
          opt.value = id;
          opt.textContent = id;
          modelSelect.appendChild(opt);
        }
        if (savedModel && choices.includes(savedModel)) {
          modelSelect.value = savedModel;
        }
        modelSelect.disabled = false;
      }
      emptyReady.classList.toggle('hidden', choices.length === 0);
      emptyNoModel.classList.toggle('hidden', choices.length > 0);
      applyModelThinkState(modelSelect.value);
      updateContextMeter();
    } catch (err) {
      statusDot.classList.remove('online');
      statusDot.classList.add('offline');
      statusText.textContent = 'Backend Disconnected';
      showNotice(err.message);
    }
  }

  function setBusy(busy) {
    sendBtn.classList.toggle('hidden', busy);
    stopBtn.classList.toggle('hidden', !busy);
    retryBtn.classList.toggle('hidden', busy || !activeMessages.some((m) => m.role === 'user'));
    promptInput.disabled = busy;
    attachBtn.disabled = busy;
    modelSelect.disabled = busy || !modelSelect.value;
  }

  const chatUiState = {
    get abortController() { return abortController; },
    set abortController(value) { abortController = value; },
    get activeMessages() { return activeMessages; },
    set activeMessages(value) { activeMessages = value; },
    get activeConvId() { return activeConvId; },
    set activeConvId(value) { activeConvId = value; },
    get attachments() { return attachments; },
    set attachments(value) { attachments = value; },
  };
  const chatUi = createChatUi({
    apiFetch,
    showNotice,
    modelSelect,
    createNewChat,
    renderAttachments,
    promptInput,
    webSearchToggle,
    thinkToggle,
    renderMessages,
    messagesEl,
    renderFormattedText,
    copyTextWithFeedback,
    setBusy,
    formatStatsText,
    renderMessageSteps,
    renderSources,
    isMessagesNearBottom,
    syncJumpBottomBtn,
    persistActiveMessages,
    refreshStatusAndInstalled,
    getCurrentStatus: () => currentStatus,
    searchProviderSelect,
    state: chatUiState,
  });
  const { sendChat } = chatUi;

  async function uploadFiles(fileList) {
    showNotice('');
    for (const file of fileList) {
      try {
        const data = await apiJson('/api/files/extract', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-Filename': encodeURIComponent(file.name),
          },
          body: file,
        });
        attachments.push(data);
      } catch (err) {
        showNotice(err.message);
      }
    }
    renderAttachments();
  }

  const searchUi = createSearchUi({
    apiJson,
    showNotice,
    SEARCH_KEY,
    webSearchToggle,
    searchProviderSelect,
    cfgDefaultProvider,
    searchTestProvider,
    cfgMaxResults,
    cfgIncludeWiki,
    cfgSearxngUrl,
    cfgTavilyUrl,
    cfgTavilyKey,
    clearTavilyKeyBtn,
    searchSaveStatus,
    searchConfigForm,
    searchTestForm,
    searchTestQuery,
    searchTestOutput,
    privacyLine: document.getElementById('privacyLine'),
  });
  const { loadSearchConfig } = searchUi;

  let lastSettingsTab = 'appearance';

  function switchTab(tab) {
    const isChat = tab === 'chat';
    const isModels = tab === 'models';
    const isSearch = tab === 'search';
    if (!isChat) lastSettingsTab = tab;
    for (const [btn, view, name] of [
      [tabAppearance, appearanceView, 'appearance'],
      [tabModels, modelsView, 'models'],
      [tabSearch, searchView, 'search'],
    ]) {
      btn.classList.toggle('active', tab === name);
      btn.toggleAttribute('aria-current', tab === name);
      view.classList.toggle('hidden', tab !== name);
    }
    shell.classList.toggle('in-settings', !isChat);
    chatView.classList.toggle('hidden', !isChat);
    chatNav.classList.toggle('hidden', !isChat);
    settingsNav.classList.toggle('hidden', isChat);
    settingsBtn.classList.toggle('hidden', !isChat);
    tabChat.classList.toggle('hidden', isChat);
    if (isModels) {
      void refreshStatusAndInstalled().then(() => {
        void loadEnvironment();
        if (currentModelsView === 'explore') {
          if (currentHubTab === 'hf' && !hfLoadedOnce) void runHfSearch();
          if (currentHubTab === 'aihub' && currentStatus?.capabilities?.supportsAihub) void loadAihubList();
        }
      });
    } else if (isSearch) {
      void loadSearchConfig();
    }
  }

  function switchModelsView(view) {
    currentModelsView = view;
    const views = [
      ['library', modelsTabLibrary, modelsLibraryPane],
      ['explore', modelsTabExplore, modelsExplorePane],
      ['setup', modelsTabSetup, modelsSetupPane],
    ];
    for (const [id, tabBtn, pane] of views) {
      const selected = id === view;
      tabBtn.classList.toggle('active', selected);
      tabBtn.setAttribute('aria-selected', String(selected));
      tabBtn.tabIndex = selected ? 0 : -1;
      pane.classList.toggle('hidden', !selected);
    }
    if (view === 'explore') {
      if (currentHubTab === 'hf' && !hfLoadedOnce) void runHfSearch();
      if (currentHubTab === 'aihub' && currentStatus?.capabilities?.supportsAihub) void loadAihubList();
    } else if (view === 'setup') {
      void loadEnvironment();
    }
  }

  function switchHubTab(hub) {
    currentHubTab = hub;
    hubAihubBtn.classList.toggle('active', hub === 'aihub');
    hubHfBtn.classList.toggle('active', hub === 'hf');
    hubLocalBtn.classList.toggle('active', hub === 'local');
    panelAihub.classList.toggle('hidden', hub !== 'aihub');
    panelHf.classList.toggle('hidden', hub !== 'hf');
    panelLocal.classList.toggle('hidden', hub !== 'local');
    if (hub === 'aihub' && currentStatus?.capabilities?.supportsAihub) void loadAihubList();
    if (hub === 'hf' && !hfLoadedOnce) void runHfSearch();
  }

  const modelsTabButtons = [modelsTabLibrary, modelsTabExplore, modelsTabSetup];
  modelsTabButtons.forEach((btn, idx) => {
    const viewId = ['library', 'explore', 'setup'][idx];
    btn.addEventListener('click', () => switchModelsView(viewId));
    btn.addEventListener('keydown', (ev) => {
      if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
      const next = (idx + (ev.key === 'ArrowRight' ? 1 : -1) + modelsTabButtons.length) % modelsTabButtons.length;
      switchModelsView(['library', 'explore', 'setup'][next]);
      modelsTabButtons[next].focus();
    });
  });
  libraryExploreBtn?.addEventListener('click', () => switchModelsView('explore'));

  tabChat.addEventListener('click', () => switchTab('chat'));
  tabModels.addEventListener('click', () => switchTab('models'));
  tabSearch.addEventListener('click', () => switchTab('search'));
  tabAppearance.addEventListener('click', () => switchTab('appearance'));
  settingsBtn.addEventListener('click', () => switchTab(lastSettingsTab));
  hubAihubBtn.addEventListener('click', () => switchHubTab('aihub'));
  hubHfBtn.addEventListener('click', () => switchHubTab('hf'));
  hubLocalBtn.addEventListener('click', () => switchHubTab('local'));

  aihubAllToggle.addEventListener('change', () => void loadAihubList());
  refreshModelsBtn.addEventListener('click', () => {
    void refreshStatusAndInstalled().then(() => {
      void loadEnvironment(true);
      if (currentStatus?.capabilities?.supportsAihub) {
        void loadAihubList();
      }
    });
  });

  runtimeSelect.addEventListener('change', async () => {
    try {
      await apiJson('/api/runtime/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ runtime: runtimeSelect.value }),
      });
      hfInspectWrap.classList.add('hidden');
      await refreshStatusAndInstalled();
      await loadEnvironment();
    } catch (err) {
      showNotice(err.message);
    }
  });

  runtimeConfigForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const ctxVal = cfgContextSize.value.trim();
    const kaVal = cfgKeepAlive.value.trim();
    runtimeCfgStatus.textContent = 'Saving…';
    saveRuntimeCfgBtn.disabled = true;
    try {
      await apiJson('/api/runtime/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          llamaServerPath: cfgLlamaPath.value.trim(),
          contextSize: ctxVal ? Number(ctxVal) : null,
          keepAliveSeconds: kaVal ? Number(kaVal) : null,
          geniexOptions: document.getElementById('cfgGeniexOptions').value.trim(),
        }),
      });
      runtimeCfgStatus.textContent = 'Saved.';
      await refreshStatusAndInstalled();
      await loadEnvironment();
    } catch (err) {
      runtimeCfgStatus.textContent = err.message;
    } finally {
      saveRuntimeCfgBtn.disabled = false;
    }
  });

  rescanEnvBtn.addEventListener('click', () => {
    void loadEnvironment(true).then(() => refreshStatusAndInstalled());
  });

  startGeniexBtn.addEventListener('click', async () => {
    startGeniexBtn.disabled = true;
    try {
      await apiJson('/api/server/start', { method: 'POST' });
      await refreshStatusAndInstalled();
    } catch (err) {
      showNotice(err.message);
    } finally {
      startGeniexBtn.disabled = false;
    }
  });

  quitAppBtn.addEventListener('click', async () => {
    const rtName = currentStatus?.runtimeLabel || 'runtime';
    if (!window.confirm(`Quit genie_chat_x and stop any ${rtName} server started by this app?`)) return;
    try {
      await apiJson('/api/app/shutdown', { method: 'POST' });
    } catch {
      // Ignore disconnect on shutdown.
    }
    window.close();
  });

  const HF_FAMILIES = [
    ['', 'All'],
    ['qwen', 'Qwen'],
    ['deepseek', 'DeepSeek'],
    ['gemma', 'Gemma'],
    ['llama', 'Llama'],
    ['mistral', 'Mistral'],
    ['glm', 'GLM'],
    ['nemotron', 'Nemotron'],
    ['lfm', 'LFM'],
    ['muse', 'Muse'],
    ['granite', 'Granite'],
    ['minicpm', 'MiniCPM'],
  ];
  const hfCompactFmt = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });

  function updateFamilyChips() {
    if (!hfFamiliesBar) return;
    for (const btn of hfFamiliesBar.querySelectorAll('button')) {
      btn.setAttribute('aria-pressed', String((btn.dataset.family || '') === hfSelectedFamily));
    }
  }

  if (hfFamiliesBar) {
    for (const [value, label] of HF_FAMILIES) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'btn btn-quiet';
      chip.dataset.family = value;
      chip.textContent = label;
      chip.setAttribute('aria-pressed', String(value === hfSelectedFamily));
      chip.addEventListener('click', () => {
        hfSelectedFamily = value;
        updateFamilyChips();
        void runHfSearch();
      });
      hfFamiliesBar.appendChild(chip);
    }
  }

  async function runHfSearch() {
    const req = ++hfSearchRequest;
    hfLoadedOnce = true;
    const typed = hfQueryInput.value.trim();
    const effectiveQuery = !hfSelectedFamily
      ? typed
      : (!typed ? hfSelectedFamily : (typed.toLowerCase().includes(hfSelectedFamily) ? typed : `${hfSelectedFamily} ${typed}`));
    const sort = hfSortSelect ? hfSortSelect.value : 'trending_score';
    if (hfSearchStatus) {
      hfSearchStatus.className = 'subtitle';
      hfSearchStatus.textContent = 'Searching Hugging Face…';
    }
    try {
      const data = await apiJson(`/api/models/hf/search?q=${encodeURIComponent(effectiveQuery)}&sort=${encodeURIComponent(sort)}`);
      if (req !== hfSearchRequest) return;
      const rows = data.results || [];
      hfResults.innerHTML = '';
      if (!rows.length) {
        hfExploreSplit?.classList.add('hidden');
        hfInspectWrap.classList.add('hidden');
        const familyLabel = HF_FAMILIES.find(([v]) => v === hfSelectedFamily)?.[1] || '';
        if (hfSearchStatus) {
          hfSearchStatus.textContent = `No ${familyLabel ? `${familyLabel} ` : ''}models match "${typed || familyLabel}". Try a shorter name.`;
        }
        return;
      }
      const familyLabel = HF_FAMILIES.find(([v]) => v === hfSelectedFamily)?.[1] || '';
      if (hfSearchStatus) {
        hfSearchStatus.textContent = `${rows.length} ${familyLabel ? `${familyLabel} ` : ''}model${rows.length === 1 ? '' : 's'} found.`;
      }
      hfExploreSplit?.classList.remove('hidden');
      const firstRepo = rows.find((r) => !r.gated) || rows[0];
      let userPicked = false;
      const selectRow = (row, repo) => {
        for (const el of hfResults.querySelectorAll('.panel-row[aria-pressed="true"]')) {
          el.setAttribute('aria-pressed', 'false');
        }
        row.setAttribute('aria-pressed', 'true');
        void inspectHfRepo(repo);
      };
      const addBadge = (row, text, state, title) => {
        const badge = document.createElement('span');
        badge.className = 'status-badge';
        if (state) badge.dataset.state = state;
        if (title) badge.title = title;
        badge.textContent = text;
        row.querySelector('.panel-row-badges').prepend(badge);
      };
      const buildRow = (r) => {
        const isSelected = r === firstRepo;
        const shortName = r.id.split('/').pop();
        const owner = r.id.split('/')[0];
        const row = document.createElement('button');
        row.type = 'button';
        row.className = 'panel-row';
        row.dataset.repo = r.id;
        row.setAttribute('aria-pressed', String(isSelected));

        const head = document.createElement('span');
        head.className = 'panel-row-head';
        const name = document.createElement('strong');
        name.textContent = shortName;
        const badges = document.createElement('span');
        badges.className = 'panel-row-badges';
        head.appendChild(name);

        const meta = document.createElement('span');
        meta.className = 'subtitle';
        meta.textContent = [
          owner,
          r.isMoe ? 'MoE' : '',
          r.parameters ? `${hfCompactFmt.format(r.parameters)} params` : '',
          `${hfCompactFmt.format(r.downloads || 0)} downloads`,
        ].filter(Boolean).join(' · ');

        row.append(head, badges, meta);
        // Drafters measured slower on GenieX, so the badge is for llama only.
        if (r.hasDrafter && currentStatus && currentStatus.activeRuntime !== 'geniex') {
          addBadge(row, 'Drafter included', '', 'Comes with a small helper model that can make answers faster.');
        }
        if (r.gated) addBadge(row, 'Needs sign-in');
        row.addEventListener('click', () => {
          userPicked = true;
          selectRow(row, r.id);
          row.focus({ preventScroll: true });
        });
        return row;
      };
      for (const r of rows) hfResults.appendChild(buildRow(r));
      void inspectHfRepo(firstRepo.id);

      if (!hfSelectedFamily || typed) return;
      const found = hfSearchStatus?.textContent || '';
      if (hfSearchStatus) hfSearchStatus.textContent = `${found} Checking which one suits this PC…`;
      let pick = null;
      try {
        pick = (await apiJson(`/api/models/hf/recommend?family=${encodeURIComponent(hfSelectedFamily)}`)).recommendation;
      } catch { /* The list is still useful without a recommendation. */ }
      if (req !== hfSearchRequest) return;
      if (!pick?.model) {
        if (hfSearchStatus) hfSearchStatus.textContent = [found, pick?.reason].filter(Boolean).join(' ');
        return;
      }
      const best = [...hfResults.children].find((el) => el.dataset.repo === pick.model.id) || buildRow(pick.model);
      addBadge(best, 'Suggested', 'ready', `This is ${pick.reason}`);
      hfResults.prepend(best);
      if (hfSearchStatus) hfSearchStatus.textContent = `${found} Suggested: ${pick.model.id.split('/').pop()}, ${pick.reason}`;
      if (!userPicked) {
        hfResults.scrollTop = 0;
        if (pick.model.id !== firstRepo.id) selectRow(best, pick.model.id);
      }
    } catch (err) {
      if (req !== hfSearchRequest) return;
      hfExploreSplit?.classList.add('hidden');
      if (hfSearchStatus) {
        hfSearchStatus.className = 'subtitle badge-err';
        hfSearchStatus.textContent = `Hugging Face could not be searched: ${err.message}`;
      }
    }
  }

  hfSearchForm.addEventListener('submit', (e) => {
    e.preventDefault();
    void runHfSearch();
  });
  hfSortSelect?.addEventListener('change', () => void runHfSearch());

  localImportForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const isLlama = currentStatus && currentStatus.activeRuntime !== 'geniex';
    void startPull({
      model: localNameInput.value.trim(),
      localPath: localPathInput.value.trim(),
      modelType: localTypeSelect.value,
      modelHub: isLlama ? 'local_gguf' : 'localfs',
    });
  });

  modelSelect.addEventListener('change', () => {
    localStorage.setItem(modelStorageKey(), modelSelect.value);
    localStorage.setItem(MODEL_KEY, modelSelect.value);
    applyModelThinkState(modelSelect.value);
  });

  useBuiltinPresetsToggle.addEventListener('change', async () => {
    try {
      await apiJson('/api/profiles', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ useBuiltinPresets: useBuiltinPresetsToggle.checked }),
      });
      await refreshStatusAndInstalled();
      if (modelUiState.editingProfileTarget && !profileEditorCard.classList.contains('hidden')) {
        await openProfileEditor(modelUiState.editingProfileTarget);
      }
    } catch (err) {
      showNotice(err.message);
    }
  });

  closeProfileBtn.addEventListener('click', () => {
    profileEditorCard.classList.add('hidden');
    modelUiState.editingProfileTarget = null;
  });

  profScopeSelect.addEventListener('change', () => {
    renderProfileInputsForScope();
  });

  profileEditorForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const key = profScopeSelect.value;
    if (!key) return;
    profileSaveStatus.textContent = 'Saving…';
    saveProfileBtn.disabled = true;
    const numOrNull = (el) => (el.value.trim() === '' ? null : Number(el.value.trim()));
    const boolOrNull = (el) => (el.value === 'true' ? true : (el.value === 'false' ? false : null));
    const strOrNull = (el) => (el.value.trim() === '' ? null : el.value.trim());

    const patch = {
      systemPrompt: strOrNull(profSystemPrompt),
      contextSize: numOrNull(profContextSize),
      maxTokens: numOrNull(profMaxTokens),
      sampling: {
        temperature: numOrNull(profTemperature),
        top_p: numOrNull(profTopP),
        top_k: numOrNull(profTopK),
        min_p: numOrNull(profMinP),
        repeat_penalty: numOrNull(profRepeatPenalty),
        presence_penalty: numOrNull(profPresencePenalty),
      },
      think: {
        supported: boolOrNull(profThinkSupported),
        defaultEnabled: boolOrNull(profThinkDefault),
        reasoningBudget: profReasoningBudgetField.classList.contains('hidden') ? null : numOrNull(profReasoningBudget),
        reasoningEffort: profReasoningBudgetField.classList.contains('hidden') ? null : strOrNull(document.getElementById('profReasoningEffort')),
      },
      llama: profGpuLayersField.classList.contains('hidden')
        ? { drafter: strOrNull(document.getElementById('profDrafter')) }
        : {
            gpuLayers: numOrNull(profGpuLayers),
            flashAttn: strOrNull(profFlashAttn),
            kvCacheTypeK: strOrNull(profKvK),
            kvCacheTypeV: strOrNull(profKvV),
            noKvOffload: boolOrNull(document.getElementById('profKvRam')),
            drafter: strOrNull(document.getElementById('profDrafter')),
            moeMode: strOrNull(document.getElementById('profMoeMode')),
            moeCacheMib: numOrNull(document.getElementById('profMoeCacheMib')),
            nCpuMoe: numOrNull(document.getElementById('profNCpuMoe')),
            parallel: numOrNull(document.getElementById('profParallel')),
            cacheRam: numOrNull(document.getElementById('profCacheRam')),
            cpuShare: numOrNull(document.getElementById('profCpuShare')),
            idleSleep: numOrNull(document.getElementById('profIdleSleep')),
            extraOptions: strOrNull(document.getElementById('profExtraOptions')),
          },
    };
    if (!document.getElementById('profGeniexFields').classList.contains('hidden')) {
      patch.geniex = {
        compute: strOrNull(document.getElementById('profCompute')),
        powerMode: strOrNull(document.getElementById('profPowerMode')),
      };
    }
    const risky = /^\s*--(tools|agent|mcp-|ui-mcp|webui-mcp)/m.test(patch.llama.extraOptions || '');
    if (risky && !window.confirm('These options let the model run commands, read and change files, or reach other programs on this PC. Save them?')) {
      profileSaveStatus.textContent = 'Not saved.';
      saveProfileBtn.disabled = false;
      return;
    }
    try {
      await apiJson('/api/profiles', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key, profile: patch }),
      });
      profileSaveStatus.textContent = 'Saved.';
      await refreshStatusAndInstalled();
      if (modelUiState.editingProfileTarget) {
        const refreshed = await apiJson(`/api/profiles/resolve?model=${encodeURIComponent(modelUiState.editingProfileTarget)}`);
        populateProfileFormFromResolved(refreshed);
      }
    } catch (err) {
      profileSaveStatus.textContent = err.message;
    } finally {
      saveProfileBtn.disabled = false;
    }
  });

  resetVariantProfileBtn.addEventListener('click', async () => {
    if (!modelUiState.editingResolved?.variantKey) return;
    profileSaveStatus.textContent = 'Resetting variant…';
    try {
      const data = await apiJson('/api/profiles/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: modelUiState.editingResolved.variantKey, scope: 'variant' }),
      });
      profileSaveStatus.textContent = 'Variant override cleared.';
      await refreshStatusAndInstalled();
      if (data.resolved) populateProfileFormFromResolved(data.resolved);
    } catch (err) {
      profileSaveStatus.textContent = err.message;
    }
  });

  resetModelProfileBtn.addEventListener('click', async () => {
    if (!modelUiState.editingResolved?.baseRepo) return;
    const baseName = modelUiState.editingResolved.baseRepo;
    if (!window.confirm(`Reset ALL profile overrides (base model and every variant) for "${baseName}"?`)) return;
    profileSaveStatus.textContent = 'Resetting model…';
    try {
      const data = await apiJson('/api/profiles/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: modelUiState.editingProfileTarget || baseName, scope: 'model' }),
      });
      profileSaveStatus.textContent = 'All model overrides cleared.';
      await refreshStatusAndInstalled();
      if (data.resolved) populateProfileFormFromResolved(data.resolved);
    } catch (err) {
      profileSaveStatus.textContent = err.message;
    }
  });

  noticeActionBtn.addEventListener('click', () => {
    if (typeof pendingNoticeAction === 'function') {
      pendingNoticeAction();
    }
  });

  thinkToggle.checked = localStorage.getItem(THINK_KEY) === 'true';
  thinkToggle.addEventListener('change', () => {
    if (modelSelect.value) {
      sessionThinkManualByModel[modelSelect.value] = true;
    }
    localStorage.setItem(THINK_KEY, String(thinkToggle.checked));
  });

  newChatBtn.addEventListener('click', () => void createNewChat().then(() => promptInput.focus()));
  getModelBtn.addEventListener('click', () => switchTab('models'));
  if (localStorage.getItem(SIDEBAR_KEY) === 'true') {
    sidebar.classList.add('collapsed');
  }
  toggleSidebarBtn.addEventListener('click', () => {
    const collapsed = sidebar.classList.toggle('collapsed');
    localStorage.setItem(SIDEBAR_KEY, String(collapsed));
  });
  convSearchInput.addEventListener('input', renderConversations);
  exportChatBtn.addEventListener('click', exportActiveConversationMarkdown);
  modelSelect.addEventListener('change', updateContextMeter);

  continueNoSearchBtn.addEventListener('click', () => {
    if (!pendingRetryPrompt) return;
    const payload = pendingRetryPrompt;
    showNotice('');
    void sendChat(payload);
  });

  retryBtn.addEventListener('click', () => {
    if (abortController || activeMessages.length === 0) return;
    const lastUserIdx = [...activeMessages].reverse().findIndex((m) => m.role === 'user');
    if (lastUserIdx === -1) return;
    const realUserIdx = activeMessages.length - 1 - lastUserIdx;
    const userMsg = activeMessages[realUserIdx];
    activeMessages = activeMessages.slice(0, realUserIdx + 1);
    void sendChat({
      promptText: userMsg.content,
      attachmentsOverride: userMsg.attachmentPayloads || [],
      isRetry: true,
    });
  });

  attachBtn.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    if (fileInput.files?.length) {
      void uploadFiles(fileInput.files);
      fileInput.value = '';
    }
  });

  dropTarget.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth += 1;
    dropOverlay.classList.remove('hidden');
  });
  dropTarget.addEventListener('dragover', (e) => e.preventDefault());
  dropTarget.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay.classList.add('hidden');
  });
  dropTarget.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropOverlay.classList.add('hidden');
    if (e.dataTransfer?.files?.length) void uploadFiles(e.dataTransfer.files);
  });

  promptInput.addEventListener('input', () => {
    promptInput.style.height = 'auto';
    promptInput.style.height = `${Math.min(promptInput.scrollHeight, 170)}px`;
    promptInput.style.overflowY = promptInput.scrollHeight > 170 ? 'auto' : 'hidden';
    updateContextMeter();
  });
  promptInput.addEventListener('paste', (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const images = [];
    for (const item of items) {
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const blob = item.getAsFile();
        if (!blob) continue;
        const ext = (item.type.split('/')[1] || 'png').replace(/[^a-z0-9]/gi, '') || 'png';
        const named = blob.name && blob.name !== 'image.png'
          ? blob
          : new File([blob], `screenshot-${Date.now()}.${ext}`, { type: item.type });
        images.push(named);
      }
    }
    if (images.length > 0) {
      e.preventDefault();
      void uploadFiles(images);
    }
  });
  promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      const txt = promptInput.value.trim();
      if (txt || attachments.length) {
        void sendChat({ promptText: txt || 'Summarize the attached document(s).' });
      }
    }
  });

  messagesEl.addEventListener('scroll', syncJumpBottomBtn);
  jumpBottomBtn.addEventListener('click', () => {
    messagesEl.scrollTop = messagesEl.scrollHeight;
    syncJumpBottomBtn();
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && abortController) {
      abortController.abort();
    }
  });

  chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const txt = promptInput.value.trim();
    if (txt || attachments.length) {
      void sendChat({ promptText: txt || 'Summarize the attached document(s).' });
    }
  });

  stopBtn.addEventListener('click', () => {
    if (abortController) abortController.abort();
  });

  for (const btn of document.querySelectorAll('.starter-btn')) {
    btn.addEventListener('click', () => {
      promptInput.value = btn.dataset.prompt || '';
      promptInput.dispatchEvent(new Event('input'));
      promptInput.focus();
    });
  }

  for (const btn of document.querySelectorAll('.chip-btn')) {
    btn.addEventListener('click', () => {
      const q = btn.dataset.quick;
      if (q) void sendChat({ promptText: q });
    });
  }

  createLaunchUi({
    apiJson,
    modelSelect,
    copyTextWithFeedback,
    showNotice,
    getBusyReason: () => {
      if (abortController) return 'a reply is still being written.';
      if (promptInput.value.trim() || attachments.length) return 'there is a message you have not sent.';
      if (document.querySelector('.edit-prompt-wrap')) return 'a message is being edited.';
      return '';
    },
  });

  async function loadProfilesSettings() {
    try {
      const data = await apiJson('/api/profiles');
      useBuiltinPresetsToggle.checked = Boolean(data.useBuiltinPresets);
    } catch {
      // Non-fatal on initial load.
    }
  }

  void refreshStatusAndInstalled().then(() => Promise.all([loadConversations(), loadSearchConfig(), loadProfilesSettings()]));
})();
