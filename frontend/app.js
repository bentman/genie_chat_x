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
  const runtimeSelect = document.getElementById('runtimeSelect');
  const tabChat = document.getElementById('tabChat');
  const tabModels = document.getElementById('tabModels');
  const tabSearch = document.getElementById('tabSearch');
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
  const emptySubtitle = document.getElementById('emptySubtitle');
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
  const hfResults = document.getElementById('hfResults');
  const hfInspectWrap = document.getElementById('hfInspectWrap');
  const hfInspectTitle = document.getElementById('hfInspectTitle');
  const hfInspectNote = document.getElementById('hfInspectNote');
  const hfVariantsTable = document.getElementById('hfVariantsTable');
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
  let activePullTimer = null;
  let currentStatus = null;
  let currentHubTab = 'aihub';
  let installedSummaryById = {};
  let editingProfileTarget = null;
  let editingResolved = null;
  const sessionThinkManualByModel = {};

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

  function appendInlineFormatted(parent, text) {
    const re = /(\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|https?:\/\/[^\s<>()]+|`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
    let last = 0;
    let match;
    while ((match = re.exec(text)) !== null) {
      if (match.index > last) {
        parent.appendChild(document.createTextNode(text.slice(last, match.index)));
      }
      const tok = match[0];
      if (tok.startsWith('[') && tok.includes('](')) {
        const splitIdx = tok.indexOf('](');
        const label = tok.slice(1, splitIdx);
        const url = tok.slice(splitIdx + 2, -1);
        const a = document.createElement('a');
        a.href = url;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = label;
        parent.appendChild(a);
      } else if (tok.startsWith('http://') || tok.startsWith('https://')) {
        const cleanUrl = tok.replace(/[.,;:!?)]+$/, '');
        const trailing = tok.slice(cleanUrl.length);
        const a = document.createElement('a');
        a.href = cleanUrl;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = cleanUrl;
        parent.appendChild(a);
        if (trailing) parent.appendChild(document.createTextNode(trailing));
      } else if (tok.startsWith('**') && tok.endsWith('**')) {
        const el = document.createElement('strong');
        el.textContent = tok.slice(2, -2);
        parent.appendChild(el);
      } else if (tok.startsWith('*') && tok.endsWith('*') && tok.length > 2) {
        const el = document.createElement('em');
        el.textContent = tok.slice(1, -1);
        parent.appendChild(el);
      } else if (tok.startsWith('`') && tok.endsWith('`')) {
        const el = document.createElement('code');
        el.textContent = tok.slice(1, -1);
        parent.appendChild(el);
      }
      last = re.lastIndex;
    }
    if (last < text.length) {
      parent.appendChild(document.createTextNode(text.slice(last)));
    }
  }

  function _parseTableRow(line) {
    const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
    return trimmed.split('|').map((c) => c.trim());
  }

  function _isTableSeparator(line) {
    const t = line.trim();
    if (!t.includes('|') || !t.includes('-')) return false;
    return /^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$/.test(t);
  }

  function renderFormattedText(container, text) {
    container.innerHTML = '';
    const value = String(text || '');
    if (!value) return;

    const lines = value.split('\n');
    let listEl = null;
    let listTag = null;
    let codeBlock = null;
    let codeLines = [];

    const closeCodeBlock = () => {
      if (!codeBlock) return;
      const codeStr = codeLines.join('\n');
      codeBlock.codeEl.textContent = codeStr;
      codeBlock.copyBtn.addEventListener('click', () => {
        void copyTextWithFeedback(codeStr, codeBlock.copyBtn);
      });
      codeBlock = null;
      codeLines = [];
    };

    for (let i = 0; i < lines.length; i += 1) {
      const rawLine = lines[i];
      const fenceMatch = rawLine.trim().match(/^```([A-Za-z0-9_+.-]*)/);
      if (fenceMatch) {
        listEl = null;
        listTag = null;
        if (!codeBlock) {
          const wrap = document.createElement('div');
          wrap.className = 'code-block';
          const head = document.createElement('div');
          head.className = 'code-block-head';
          const langSpan = document.createElement('span');
          langSpan.textContent = fenceMatch[1] || 'code';
          const copyBtn = document.createElement('button');
          copyBtn.type = 'button';
          copyBtn.className = 'btn-copy-inline';
          copyBtn.textContent = 'Copy';
          head.append(langSpan, copyBtn);
          const pre = document.createElement('pre');
          const codeEl = document.createElement('code');
          pre.appendChild(codeEl);
          wrap.append(head, pre);
          container.appendChild(wrap);
          codeBlock = { codeEl, copyBtn };
          codeLines = [];
        } else {
          closeCodeBlock();
        }
        continue;
      }

      if (codeBlock) {
        codeLines.push(rawLine);
        continue;
      }

      if (
        rawLine.includes('|')
        && i + 1 < lines.length
        && _isTableSeparator(lines[i + 1])
      ) {
        listEl = null;
        listTag = null;
        const wrap = document.createElement('div');
        wrap.className = 'table-wrap';
        const table = document.createElement('table');
        table.className = 'md-table';
        const thead = document.createElement('thead');
        const headTr = document.createElement('tr');
        for (const h of _parseTableRow(rawLine)) {
          const th = document.createElement('th');
          appendInlineFormatted(th, h);
          headTr.appendChild(th);
        }
        thead.appendChild(headTr);
        const tbody = document.createElement('tbody');
        i += 1;
        while (i + 1 < lines.length && lines[i + 1].trim().includes('|') && lines[i + 1].trim() !== '') {
          i += 1;
          const tr = document.createElement('tr');
          for (const cell of _parseTableRow(lines[i])) {
            const td = document.createElement('td');
            appendInlineFormatted(td, cell);
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
        }
        table.append(thead, tbody);
        wrap.appendChild(table);
        container.appendChild(wrap);
        continue;
      }

      const heading = rawLine.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        listEl = null;
        listTag = null;
        const level = heading[1].length;
        const hEl = document.createElement(`h${level}`);
        hEl.className = `md-h${level}`;
        appendInlineFormatted(hEl, heading[2]);
        container.appendChild(hEl);
        continue;
      }

      const ulMatch = rawLine.match(/^\s*[-*]\s+(.+)$/);
      const olMatch = !ulMatch ? rawLine.match(/^\s*\d+\.\s+(.+)$/) : null;
      if (ulMatch || olMatch) {
        const wantTag = ulMatch ? 'ul' : 'ol';
        if (!listEl || listTag !== wantTag) {
          listEl = document.createElement(wantTag);
          listTag = wantTag;
          container.appendChild(listEl);
        }
        const li = document.createElement('li');
        appendInlineFormatted(li, (ulMatch || olMatch)[1]);
        listEl.appendChild(li);
        continue;
      }

      listEl = null;
      listTag = null;
      if (!rawLine.trim()) {
        container.appendChild(document.createElement('br'));
        continue;
      }
      const lineDiv = document.createElement('div');
      appendInlineFormatted(lineDiv, rawLine);
      container.appendChild(lineDiv);
    }

    closeCodeBlock();
  }

  function renderSources(container, sources) {
    container.innerHTML = '';
    if (!Array.isArray(sources) || sources.length === 0) {
      container.classList.add('hidden');
      return;
    }
    container.classList.remove('hidden');
    const lbl = document.createElement('span');
    lbl.className = 'sources-label';
    lbl.textContent = 'Based on search snippets:';
    container.appendChild(lbl);

    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src.url !== 'string') continue;
      if (!src.url.startsWith('http://') && !src.url.startsWith('https://')) continue;
      const a = document.createElement('a');
      a.className = 'source-pill';
      a.href = src.url;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.title = src.snippet ? `${src.title}\n${src.snippet}` : src.title;
      const badgeNum = src.citationIndex || (i + 1);
      a.textContent = `[${badgeNum}] ${src.title || src.url}`;
      container.appendChild(a);
    }
  }

  function normalizeMessageSteps(msg) {
    if (Array.isArray(msg.steps) && msg.steps.length > 0) return msg.steps;
    if (msg.reasoning) return [{ type: 'thinking', stepIndex: 0, text: msg.reasoning }];
    return [];
  }

  function renderMessageSteps(stepsWrap, msg, openLastThinking = false) {
    if (!stepsWrap) return;
    stepsWrap.innerHTML = '';
    stepsWrap._thinkingBodies = {};
    stepsWrap._searchNodes = {};

    const steps = normalizeMessageSteps(msg);
    if (steps.length === 0) {
      stepsWrap.classList.add('hidden');
      return;
    }
    stepsWrap.classList.remove('hidden');

    for (let i = 0; i < steps.length; i += 1) {
      const step = steps[i];
      if (!step || typeof step !== 'object') continue;
      if (step.type === 'thinking') {
        const details = document.createElement('details');
        details.className = 'thinking-box';
        if (openLastThinking && i === steps.length - 1) details.open = true;
        const summary = document.createElement('summary');
        summary.textContent = 'Thinking';
        const tBody = document.createElement('div');
        tBody.className = 'thinking-body';
        tBody.textContent = step.text || '';
        details.append(summary, tBody);
        stepsWrap.appendChild(details);
        const sIdx = typeof step.stepIndex === 'number' ? step.stepIndex : i;
        stepsWrap._thinkingBodies[sIdx] = { details, body: tBody };
      } else if (step.type === 'search') {
        const details = document.createElement('details');
        details.className = 'step-box step-search';
        if (step.status === 'error') details.open = true;
        const summary = document.createElement('summary');
        const qText = step.query || '';
        if (step.status === 'running') {
          summary.textContent = `Searching web: "${qText}"…`;
        } else if (step.status === 'error') {
          summary.textContent = `Web search failed: "${qText}"`;
        } else {
          const hitCount = Array.isArray(step.results) ? step.results.length : 0;
          summary.textContent = `Searched web: "${qText}" (${hitCount} result${hitCount === 1 ? '' : 's'})`;
        }
        const sBody = document.createElement('div');
        sBody.className = 'step-search-body';
        if (step.error) {
          const errEl = document.createElement('div');
          errEl.className = 'step-search-error';
          errEl.textContent = step.error;
          sBody.appendChild(errEl);
        }
        if (Array.isArray(step.warnings) && step.warnings.length > 0) {
          const warnEl = document.createElement('div');
          warnEl.className = 'step-search-warn';
          warnEl.textContent = step.warnings.join('; ');
          sBody.appendChild(warnEl);
        }
        if (Array.isArray(step.results) && step.results.length > 0) {
          const listWrap = document.createElement('div');
          listWrap.className = 'step-search-sources';
          for (let j = 0; j < step.results.length; j += 1) {
            const src = step.results[j];
            if (!src || typeof src.url !== 'string') continue;
            if (!src.url.startsWith('http://') && !src.url.startsWith('https://')) continue;
            const a = document.createElement('a');
            a.className = 'source-pill';
            a.href = src.url;
            a.target = '_blank';
            a.rel = 'noopener noreferrer';
            a.title = src.snippet ? `${src.title}\n${src.snippet}` : src.title;
            const badgeNum = src.citationIndex || (j + 1);
            a.textContent = `[${badgeNum}] ${src.title || src.url}`;
            listWrap.appendChild(a);
          }
          sBody.appendChild(listWrap);
        }
        details.append(summary, sBody);
        stepsWrap.appendChild(details);
        stepsWrap._searchNodes[step.id || String(i)] = { details, summary, body: sBody };
      }
    }
  }

  function formatStatsText(stats) {
    if (!stats || typeof stats !== 'object') return '';
    const parts = [];
    if (typeof stats.decodeTokPerSec === 'number' && stats.decodeTokPerSec > 0) {
      parts.push(`${stats.decodeTokPerSec.toFixed(1)} tok/s`);
    }
    if (typeof stats.completionTokens === 'number' && stats.completionTokens > 0) {
      parts.push(`${stats.completionTokens} tokens`);
    }
    if (typeof stats.cachedTokens === 'number' && stats.cachedTokens > 0) {
      parts.push(`${stats.cachedTokens} cached`);
    }
    return parts.join(' • ');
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
    renderFormattedText(body, msg.content || '');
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
    for (const m of activeMessages) {
      used += 8 + Math.ceil(String(m.content || '').length / 3.5);
      for (const a of (m.attachmentPayloads || [])) {
        used += a && a.kind === 'image' ? 512 : Math.ceil(String(a?.text || '').length / 3.5);
      }
    }
    for (const a of attachments) {
      used += a && a.kind === 'image' ? 512 : Math.ceil(String(a?.text || '').length / 3.5);
    }
    used += Math.ceil((promptInput.value || '').length / 3.5);

    const summary = (modelSelect.value && installedSummaryById[modelSelect.value]) || {};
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

  function renderConversations() {
    convList.innerHTML = '';
    const filter = (convSearchInput?.value || '').trim().toLowerCase();
    for (const c of conversations) {
      if (filter && !(c.title || 'New Chat').toLowerCase().includes(filter)) continue;
      const row = document.createElement('div');
      row.className = `conv-item${c.id === activeConvId ? ' active' : ''}`;
      row.addEventListener('click', () => { void selectConversation(c.id); });

      const title = document.createElement('span');
      title.className = 'conv-title';
      title.textContent = c.title || 'New Chat';
      title.title = c.title || 'New Chat';

      const actions = document.createElement('div');
      actions.className = 'conv-actions';

      const renameBtn = document.createElement('button');
      renameBtn.type = 'button';
      renameBtn.title = 'Rename';
      renameBtn.textContent = '✎';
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
      delBtn.textContent = '🗑';
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        void apiJson(`/api/conversations/${encodeURIComponent(c.id)}`, { method: 'DELETE' })
          .then(async () => {
            if (activeConvId === c.id) {
              activeConvId = null;
              activeMessages = [];
            }
            await loadConversations();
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
            label: 'Open Models Tab',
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

  async function persistActiveMessages(autoTitle) {
    if (!activeConvId) return;
    await apiJson(`/api/conversations/${encodeURIComponent(activeConvId)}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: activeMessages,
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
    for (const key of ['geniex', 'llama-cuda', 'llama-cpu', 'llama-vulkan']) {
      const rt = runtimes[key];
      if (!rt) continue;
      if (os.nativeArch === 'x64' && key === 'geniex') continue;
      if (os.nativeArch === 'arm64' && key !== 'geniex') continue;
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
    cfgLlamaPathField.classList.toggle('hidden', isArm64);
    cfgKeepAliveField.classList.toggle('hidden', !isArm64);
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
      installedHeading.textContent = 'Installed Models — Qualcomm GenieX';
      localImportHint.textContent = 'Copy a local model folder or .zip into GenieX.';
      localSubmitBtn.textContent = 'Import Copy';
      emptySubtitle.textContent = 'Ask a question, drop a file or image, or turn on Web Search.';
      promptInput.placeholder = 'Message GenieX, paste screenshot, or drop file…';
      quitAppBtn.title = 'Stop app and any owned GenieX server';
    } else {
      installedHeading.textContent = `Installed Models — ${status.runtimeLabel || 'llama.cpp'}`;
      localImportHint.textContent = 'Link an existing .gguf file or folder in place (no copy; removing never deletes your files).';
      localSubmitBtn.textContent = 'Link Local GGUF';
      emptySubtitle.textContent = 'Ask a question, drop a file or image, or turn on Web Search.';
      promptInput.placeholder = `Message ${status.runtimeLabel || 'llama.cpp'}, paste screenshot, or drop file…`;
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
      runtimeSelect.classList.toggle('hidden', !status.showRuntimeSelector);

      statusDot.classList.remove('online', 'offline');
      if (status.serverRunning) {
        statusDot.classList.add('online');
        if (status.loadState === 'loading') {
          statusText.textContent = `${status.runtimeLabel} Loading model…`;
        } else {
          const loadedDesc = status.loadedModel
            ? `loaded: ${status.loadedModel}${status.loadedDevice ? ` (${status.loadedDevice})` : ''}`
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
              `CUDA Toolkit v${ver} is detected, but llama.exe was not found. Install via \`irm https://llama.app/install.ps1 | iex\` or set Custom llama.exe Path in Models.`,
              false,
              null,
              { label: 'Open Models & Setup', onClick: () => switchTab('models') },
            );
          }
        } else {
          statusDot.classList.add('offline');
          statusText.textContent = `${status.runtimeLabel} (${status.runtimeStatus || 'setup needed'})`;
        }
        startGeniexBtn.classList.add('hidden');
      }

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
        opt.textContent = 'No installed models (open Models tab)';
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

  async function sendChat({
    promptText,
    attachmentsOverride = null,
    skipSearch = false,
    forceSearch = false,
    isRetry = false,
  }) {
    if (abortController) return;
    showNotice('');

    const model = modelSelect.value;
    if (!model) {
      showNotice('No installed model selected. Open the Models tab to pull one.');
      return;
    }

    if (!activeConvId) await createNewChat();

    let currentAttachments = attachmentsOverride;
    let priorHistory = activeMessages.slice();
    if (!isRetry) {
      const useDraftAttachments = attachmentsOverride === null;
      currentAttachments = useDraftAttachments ? attachments.slice() : attachmentsOverride.slice();
      const userMsg = {
        role: 'user',
        content: promptText,
        attachments: currentAttachments.map((a) => a.filename),
        attachmentPayloads: currentAttachments,
      };
      activeMessages.push(userMsg);
      if (useDraftAttachments) {
        attachments = [];
        renderAttachments();
        promptInput.value = '';
        promptInput.style.height = 'auto';
        promptInput.style.overflowY = 'hidden';
      }
    } else {
      priorHistory = activeMessages.slice(0, -1);
    }

    const useWebSearch = forceSearch || (!skipSearch && webSearchToggle.checked);
    const offerWebSearch = !skipSearch && webSearchToggle.checked && !forceSearch;
    const needsModelLoad = currentStatus && currentStatus.activeRuntime !== 'geniex' && currentStatus.loadedModel !== model;
    const initialPlaceholder = forceSearch
      ? 'Searching web…'
      : (needsModelLoad ? 'Loading model & generating…' : 'Generating…');

    const assistantMsg = {
      role: 'assistant',
      model,
      content: '',
      reasoning: '',
      steps: [],
      sources: [],
      disclosures: [],
      stats: null,
      error: false,
      webSearchOffered: offerWebSearch,
      usedWebSearch: null,
      _streaming: true,
    };
    activeMessages.push(assistantMsg);
    renderMessages();

    const assistantNode = messagesEl.lastElementChild;
    renderFormattedText(assistantNode._body, initialPlaceholder);
    abortController = new AbortController();
    setBusy(true);

    try {
      const res = await apiFetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model,
          prompt: promptText,
          history: priorHistory,
          attachments: currentAttachments || [],
          webSearch: useWebSearch,
          searchProvider: searchProviderSelect.value || undefined,
          forceSearch,
          enableThink: thinkToggle.checked,
        }),
        signal: abortController.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      let currentEvent = 'message';
      const seenSourceUrls = new Set();

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });

        let nl;
        while ((nl = buf.indexOf('\n')) !== -1) {
          const line = buf.slice(0, nl).trimEnd();
          buf = buf.slice(nl + 1);
          if (!line) {
            currentEvent = 'message';
            continue;
          }
          if (line.startsWith('event:')) {
            currentEvent = line.slice(6).trim();
            continue;
          }
          if (!line.startsWith('data:')) continue;
          let payload;
          try {
            payload = JSON.parse(line.slice(5).trim());
          } catch {
            continue;
          }

          if (currentEvent === 'error') {
            throw new Error(payload.error || 'Runtime error during generation');
          } else if (currentEvent === 'stats') {
            assistantMsg.stats = Object.assign({}, assistantMsg.stats || {}, payload);
            const txt = formatStatsText(assistantMsg.stats);
            if (txt) {
              assistantNode._statsEl.textContent = txt;
              assistantNode._statsEl.classList.remove('hidden');
            }
          } else if (currentEvent === 'budget' && Array.isArray(payload.disclosures)) {
            assistantMsg.disclosures = payload.disclosures;
            assistantNode._disclosure.textContent = payload.disclosures.join(' ');
            assistantNode._disclosure.classList.remove('hidden');
          } else if (currentEvent === 'tool_start') {
            const stick = isMessagesNearBottom();
            assistantMsg.steps.push({
              type: 'search',
              id: payload.id || `search_${assistantMsg.steps.length}`,
              query: payload.query || '',
              status: 'running',
              results: [],
              warnings: [],
              error: null,
            });
            renderMessageSteps(assistantNode._stepsWrap, assistantMsg, false);
            if (!assistantMsg.content) {
              renderFormattedText(assistantNode._body, 'Searching web…');
            }
            if (stick) messagesEl.scrollTop = messagesEl.scrollHeight;
            syncJumpBottomBtn();
          } else if (currentEvent === 'tool_result') {
            const stick = isMessagesNearBottom();
            const targetId = payload.id;
            let searchStep = null;
            for (let k = assistantMsg.steps.length - 1; k >= 0; k -= 1) {
              const s = assistantMsg.steps[k];
              if (s.type === 'search' && (!targetId || s.id === targetId)) {
                searchStep = s;
                break;
              }
            }
            if (!searchStep) {
              searchStep = {
                type: 'search',
                id: targetId || `search_${assistantMsg.steps.length}`,
                query: payload.query || '',
                status: 'done',
                results: [],
                warnings: [],
                error: null,
              };
              assistantMsg.steps.push(searchStep);
            }
            searchStep.query = payload.query || searchStep.query;
            searchStep.provider = payload.provider || searchStep.provider;
            searchStep.results = Array.isArray(payload.results) ? payload.results : [];
            searchStep.warnings = Array.isArray(payload.warnings) ? payload.warnings : [];
            searchStep.error = payload.error || null;
            searchStep.status = payload.error ? 'error' : 'done';
            for (const item of searchStep.results) {
              if (item && typeof item.url === 'string' && !seenSourceUrls.has(item.url)) {
                seenSourceUrls.add(item.url);
                assistantMsg.sources.push(item);
              }
            }
            renderMessageSteps(assistantNode._stepsWrap, assistantMsg, false);
            renderSources(assistantNode._sourcesWrap, assistantMsg.sources);
            if (!assistantMsg.content) {
              renderFormattedText(assistantNode._body, thinkToggle.checked ? 'Thinking…' : 'Generating…');
            }
            if (stick) messagesEl.scrollTop = messagesEl.scrollHeight;
            syncJumpBottomBtn();
          } else if (currentEvent === 'done') {
            if (typeof payload.usedWebSearch === 'boolean') {
              assistantMsg.usedWebSearch = payload.usedWebSearch;
            }
          } else if (currentEvent === 'delta') {
            const stick = isMessagesNearBottom();
            if (payload.reasoning) {
              const stepIdx = typeof payload.stepIndex === 'number' ? payload.stepIndex : 0;
              let tStep = assistantMsg.steps.find((s) => s.type === 'thinking' && s.stepIndex === stepIdx);
              if (!tStep) {
                tStep = { type: 'thinking', stepIndex: stepIdx, text: '' };
                assistantMsg.steps.push(tStep);
                renderMessageSteps(assistantNode._stepsWrap, assistantMsg, !assistantMsg.content);
              }
              if (!assistantMsg.content) {
                renderFormattedText(assistantNode._body, '');
              }
              tStep.text += payload.reasoning;
              assistantMsg.reasoning += payload.reasoning;
              const tNode = assistantNode._stepsWrap?._thinkingBodies?.[stepIdx];
              if (tNode) {
                if (!assistantMsg.content) tNode.details.open = true;
                tNode.body.textContent = tStep.text;
              }
            }
            if (payload.content) {
              assistantMsg.content += payload.content;
              renderFormattedText(assistantNode._body, assistantMsg.content);
              if (assistantNode._copyBtn) assistantNode._copyBtn.classList.remove('hidden');
            }
            if (stick) messagesEl.scrollTop = messagesEl.scrollHeight;
            syncJumpBottomBtn();
          }
        }
      }

      delete assistantMsg._streaming;
      if (!assistantMsg.content) {
        const hasThinking = Boolean(
          assistantMsg.reasoning || assistantMsg.steps.some((s) => s.type === 'thinking' && s.text),
        );
        assistantMsg.content = hasThinking
          ? '(Finished reasoning without a final reply — expand Thinking above or turn Think off.)'
          : '(No response returned by model)';
        renderFormattedText(assistantNode._body, assistantMsg.content);
      }
      if (
        assistantNode._searchAnywayRow
        && assistantMsg.webSearchOffered
        && assistantMsg.usedWebSearch === false
        && !assistantMsg.error
      ) {
        assistantNode._searchAnywayRow.classList.remove('hidden');
      }
      await persistActiveMessages(promptText);
    } catch (err) {
      delete assistantMsg._streaming;
      if (err.name === 'AbortError') {
        if (!assistantMsg.content) {
          assistantMsg.content = '[Stopped]';
          renderFormattedText(assistantNode._body, assistantMsg.content);
        }
        await persistActiveMessages(promptText).catch(() => {});
      } else {
        assistantMsg.error = true;
        assistantMsg.content = `Error: ${err.message}`;
        renderFormattedText(assistantNode._body, assistantMsg.content);
        showNotice(`Chat error: ${err.message}`);
      }
    } finally {
      abortController = null;
      setBusy(false);
      promptInput.focus();
      if (
        currentStatus
        && (!currentStatus.serverRunning || currentStatus.loadedModel !== model)
      ) {
        void refreshStatusAndInstalled();
      }
    }
  }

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

  function badgeClass(tier) {
    if (tier === 'comfortable' || tier === 'npu_recommended' || tier === 'npu_native') return 'badge badge-ok';
    if (tier === 'tight' || tier === 'gpu_cpu_supported') return 'badge badge-warn';
    if (tier === 'exceeds') return 'badge badge-err';
    return 'badge';
  }

  function applyModelThinkState(modelId) {
    const label = thinkToggle.closest('label');
    const summary = modelId ? installedSummaryById[modelId] : null;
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
    editingResolved = resolved;
    const isGeniex = currentStatus && currentStatus.activeRuntime === 'geniex';
    for (const el of [profReasoningBudgetField, profGpuLayersField, profFlashAttnField, profKvKField, profKvVField]) {
      el.classList.toggle('hidden', isGeniex);
    }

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
    if (!editingResolved) return;
    const { layer, inherited } = _readInheritedLayer(editingResolved, profScopeSelect.value);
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
  }

  async function openProfileEditor(target) {
    editingProfileTarget = target;
    profileSaveStatus.textContent = '';
    profScopeSelect.innerHTML = '';
    const resolved = await apiJson(`/api/profiles/resolve?model=${encodeURIComponent(target)}`);
    useBuiltinPresetsToggle.checked = Boolean(resolved.useBuiltinPresets);
    populateProfileFormFromResolved(resolved);
    profileEditorCard.classList.remove('hidden');
    profileEditorCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function renderInstalledTable(models) {
    installedList.innerHTML = '';
    installedSummaryById = {};
    if (!models.length) {
      installedList.textContent = 'No models installed yet.';
      return;
    }
    const table = document.createElement('table');
    table.innerHTML = '<thead><tr><th>Model</th><th>Runtime</th><th>Type</th><th>Precisions</th><th>Size</th><th>Actions</th></tr></thead>';
    const tbody = document.createElement('tbody');
    const isLlama = currentStatus && currentStatus.activeRuntime !== 'geniex';

    for (const m of models) {
      const tr = document.createElement('tr');
      const tdName = document.createElement('td');
      tdName.textContent = m.name;
      const tdRt = document.createElement('td');
      tdRt.textContent = m.runtime === 'qairt' ? 'QAIRT (NPU)' : m.runtime;
      const tdType = document.createElement('td');
      tdType.textContent = m.type;
      const tdPrecs = document.createElement('td');
      tdPrecs.textContent = (m.precisions || []).join(', ');
      const tdSize = document.createElement('td');
      tdSize.textContent = formatSize(m.sizeBytes);
      const tdAct = document.createElement('td');

      for (const p of (m.precisions || [])) {
        const variantMeta = (m.variants && m.variants[p]) || {};
        const isExternal = Boolean(variantMeta.external || m.externalModelId);
        const target = isExternal ? (m.externalModelId || m.name) : `${m.name}:${p}`;
        const summary = Object.assign({}, variantMeta.profileSummary || m.profileSummary || {});
        summary.effectiveContextTokens = variantMeta.effectiveContextTokens || m.effectiveContextTokens || null;
        installedSummaryById[target] = summary;
        const isLinked = isLlama && !isExternal && variantMeta.managed === false;
        const isLoaded = isLlama && (currentStatus?.loadedModel === target || isExternal) && currentStatus?.serverRunning;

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

      tr.append(tdName, tdRt, tdType, tdPrecs, tdSize, tdAct);
      tbody.appendChild(tr);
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
      table.innerHTML = '<thead><tr><th>Quant</th><th>Files / Size</th><th>Compatibility</th><th>Memory Estimate</th><th>Action</th></tr></thead>';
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
        tdC.appendChild(cb);

        const tdM = document.createElement('td');
        const mb = document.createElement('span');
        mb.className = badgeClass(v.memoryFit?.tier);
        mb.textContent = v.memoryFit?.label || '';
        tdM.appendChild(mb);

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

        tr.append(tdQ, tdS, tdC, tdM, tdA);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      hfVariantsTable.appendChild(table);
    } catch (err) {
      hfInspectTitle.textContent = repoId;
      hfInspectNote.textContent = err.message;
    }
  }

  async function startPull(payload) {
    if (activePullTimer) {
      clearTimeout(activePullTimer);
      activePullTimer = null;
    }
    pullBanner.classList.remove('hidden');
    pullTitle.textContent = `Downloading ${payload.model}${payload.precision ? `:${payload.precision}` : ''}…`;
    pullPct.textContent = '0%';
    pullBar.style.width = '0%';
    pullMsg.textContent = 'Starting…';

    try {
      const job = await apiJson('/api/models/pull', {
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
            activePullTimer = setTimeout(poll, 1000);
            return;
          }
          pullTitle.textContent = st.status === 'completed'
            ? `Completed: ${st.target}`
            : `Failed: ${st.target}`;
          await refreshStatusAndInstalled();
        } catch (err) {
          pullMsg.textContent = err.message;
        }
      };
      activePullTimer = setTimeout(poll, 700);
    } catch (err) {
      pullTitle.textContent = 'Pull failed to start';
      pullMsg.textContent = err.message;
    }
  }

  async function loadSearchConfig() {
    try {
      const cfg = await apiJson('/api/search/config');
      cfgDefaultProvider.value = cfg.defaultProvider || 'auto';
      searchProviderSelect.value = cfg.defaultProvider || 'auto';
      searchTestProvider.value = cfg.defaultProvider || 'auto';
      cfgMaxResults.value = String(cfg.maxResults || 5);
      cfgIncludeWiki.checked = Boolean(cfg.includeWikipedia);
      cfgSearxngUrl.value = cfg.searxngUrl || 'http://127.0.0.1:8080';
      cfgTavilyUrl.value = cfg.tavilyUrl || 'https://api.tavily.com/search';
      cfgTavilyKey.value = '';
      if (cfg.tavilyKeySource === 'saved') {
        cfgTavilyKey.placeholder = 'Saved locally (leave blank to keep)';
        clearTavilyKeyBtn.classList.remove('hidden');
      } else if (cfg.tavilyKeySource === 'env') {
        cfgTavilyKey.placeholder = 'Using TAVILY_API_KEY from environment';
        clearTavilyKeyBtn.classList.add('hidden');
      } else {
        cfgTavilyKey.placeholder = 'tvly-...';
        clearTavilyKeyBtn.classList.add('hidden');
      }
    } catch (err) {
      searchSaveStatus.textContent = err.message;
    }
  }

  function switchTab(tab) {
    const isChat = tab === 'chat';
    const isModels = tab === 'models';
    const isSearch = tab === 'search';
    tabChat.classList.toggle('active', isChat);
    tabModels.classList.toggle('active', isModels);
    tabSearch.classList.toggle('active', isSearch);
    toggleSidebarBtn.classList.toggle('hidden', !isChat);
    chatView.classList.toggle('hidden', !isChat);
    modelsView.classList.toggle('hidden', !isModels);
    searchView.classList.toggle('hidden', !isSearch);
    if (isModels) {
      void refreshStatusAndInstalled().then(() => {
        void loadEnvironment();
        if (currentStatus?.capabilities?.supportsAihub) {
          void loadAihubList();
        }
      });
    } else if (isSearch) {
      void loadSearchConfig();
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
  }

  tabChat.addEventListener('click', () => switchTab('chat'));
  tabModels.addEventListener('click', () => switchTab('models'));
  tabSearch.addEventListener('click', () => switchTab('search'));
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

  hfSearchForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = hfQueryInput.value.trim();
    if (!q) return;
    hfResults.textContent = 'Searching Hugging Face…';
    hfInspectWrap.classList.add('hidden');
    try {
      const data = await apiJson(`/api/models/hf/search?q=${encodeURIComponent(q)}`);
      const rows = data.results || [];
      hfResults.innerHTML = '';
      if (!rows.length) {
        hfResults.textContent = 'No GGUF repositories matched.';
        return;
      }
      const table = document.createElement('table');
      table.innerHTML = '<thead><tr><th>Repository</th><th>Downloads</th><th>Action</th></tr></thead>';
      const tbody = document.createElement('tbody');
      for (const r of rows) {
        const tr = document.createElement('tr');
        const tdId = document.createElement('td');
        tdId.textContent = `${r.id}${r.gated ? ' (gated)' : ''}`;
        const tdDl = document.createElement('td');
        tdDl.textContent = Number(r.downloads || 0).toLocaleString();
        const tdAct = document.createElement('td');
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn btn-secondary btn-sm';
        btn.textContent = 'Inspect Quants';
        btn.addEventListener('click', () => void inspectHfRepo(r.id));
        tdAct.appendChild(btn);
        tr.append(tdId, tdDl, tdAct);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      hfResults.appendChild(table);
    } catch (err) {
      hfResults.textContent = err.message;
    }
  });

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
      if (editingProfileTarget && !profileEditorCard.classList.contains('hidden')) {
        await openProfileEditor(editingProfileTarget);
      }
    } catch (err) {
      showNotice(err.message);
    }
  });

  closeProfileBtn.addEventListener('click', () => {
    profileEditorCard.classList.add('hidden');
    editingProfileTarget = null;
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
      },
      llama: profGpuLayersField.classList.contains('hidden')
        ? {}
        : {
            gpuLayers: numOrNull(profGpuLayers),
            flashAttn: strOrNull(profFlashAttn),
            kvCacheTypeK: strOrNull(profKvK),
            kvCacheTypeV: strOrNull(profKvV),
          },
    };
    try {
      await apiJson('/api/profiles', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key, profile: patch }),
      });
      profileSaveStatus.textContent = 'Saved.';
      await refreshStatusAndInstalled();
      if (editingProfileTarget) {
        const refreshed = await apiJson(`/api/profiles/resolve?model=${encodeURIComponent(editingProfileTarget)}`);
        populateProfileFormFromResolved(refreshed);
      }
    } catch (err) {
      profileSaveStatus.textContent = err.message;
    } finally {
      saveProfileBtn.disabled = false;
    }
  });

  resetVariantProfileBtn.addEventListener('click', async () => {
    if (!editingResolved?.variantKey) return;
    profileSaveStatus.textContent = 'Resetting variant…';
    try {
      const data = await apiJson('/api/profiles/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: editingResolved.variantKey, scope: 'variant' }),
      });
      profileSaveStatus.textContent = 'Variant override cleared.';
      await refreshStatusAndInstalled();
      if (data.resolved) populateProfileFormFromResolved(data.resolved);
    } catch (err) {
      profileSaveStatus.textContent = err.message;
    }
  });

  resetModelProfileBtn.addEventListener('click', async () => {
    if (!editingResolved?.baseRepo) return;
    const baseName = editingResolved.baseRepo;
    if (!window.confirm(`Reset ALL profile overrides (base model and every variant) for "${baseName}"?`)) return;
    profileSaveStatus.textContent = 'Resetting model…';
    try {
      const data = await apiJson('/api/profiles/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: editingProfileTarget || baseName, scope: 'model' }),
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

  function syncSearchProviderVisibility() {
    searchProviderSelect.classList.toggle('hidden', !webSearchToggle.checked);
  }

  webSearchToggle.checked = localStorage.getItem(SEARCH_KEY) === 'true';
  syncSearchProviderVisibility();
  webSearchToggle.addEventListener('change', () => {
    localStorage.setItem(SEARCH_KEY, String(webSearchToggle.checked));
    syncSearchProviderVisibility();
  });

  searchProviderSelect.addEventListener('change', async () => {
    try {
      await apiJson('/api/search/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ defaultProvider: searchProviderSelect.value }),
      });
      cfgDefaultProvider.value = searchProviderSelect.value;
      searchTestProvider.value = searchProviderSelect.value;
    } catch (err) {
      showNotice(err.message);
    }
  });

  searchConfigForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    searchSaveStatus.textContent = 'Saving…';
    const body = {
      defaultProvider: cfgDefaultProvider.value,
      maxResults: Number(cfgMaxResults.value || 5),
      includeWikipedia: cfgIncludeWiki.checked,
      searxngUrl: cfgSearxngUrl.value.trim(),
      tavilyUrl: cfgTavilyUrl.value.trim(),
    };
    if (cfgTavilyKey.value.trim()) {
      body.tavilyApiKey = cfgTavilyKey.value.trim();
    }
    try {
      await apiJson('/api/search/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      searchSaveStatus.textContent = 'Saved.';
      await loadSearchConfig();
    } catch (err) {
      searchSaveStatus.textContent = err.message;
    }
  });

  clearTavilyKeyBtn.addEventListener('click', async () => {
    try {
      await apiJson('/api/search/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tavilyApiKey: '' }),
      });
      searchSaveStatus.textContent = 'Cleared saved Tavily key.';
      await loadSearchConfig();
    } catch (err) {
      searchSaveStatus.textContent = err.message;
    }
  });

  searchTestForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = searchTestQuery.value.trim();
    if (!q) return;
    searchTestOutput.textContent = 'Searching…';
    try {
      const data = await apiJson('/api/search/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, provider: searchTestProvider.value }),
      });
      searchTestOutput.innerHTML = '';
      const info = document.createElement('p');
      info.className = 'subtitle';
      info.textContent = `Provider used: ${data.provider} • Query sent: "${data.query}" • Results: ${(data.results || []).length}`;
      searchTestOutput.appendChild(info);

      const table = document.createElement('table');
      table.innerHTML = '<thead><tr><th>Title</th><th>Source</th><th>Snippet</th></tr></thead>';
      const tbody = document.createElement('tbody');
      for (const r of data.results || []) {
        const tr = document.createElement('tr');
        const tdT = document.createElement('td');
        if (r.url && (r.url.startsWith('http://') || r.url.startsWith('https://'))) {
          const a = document.createElement('a');
          a.href = r.url;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          a.textContent = r.title;
          tdT.appendChild(a);
        } else {
          tdT.textContent = r.title;
        }
        const tdS = document.createElement('td');
        tdS.textContent = r.source;
        const tdB = document.createElement('td');
        tdB.textContent = r.snippet;
        tr.append(tdT, tdS, tdB);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      searchTestOutput.appendChild(table);
    } catch (err) {
      searchTestOutput.textContent = `Error: ${err.message}`;
    }
  });

  thinkToggle.checked = localStorage.getItem(THINK_KEY) === 'true';
  thinkToggle.addEventListener('change', () => {
    if (modelSelect.value) {
      sessionThinkManualByModel[modelSelect.value] = true;
    }
    localStorage.setItem(THINK_KEY, String(thinkToggle.checked));
  });

  newChatBtn.addEventListener('click', () => void createNewChat());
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
      promptInput.focus();
    });
  }

  for (const btn of document.querySelectorAll('.chip-btn')) {
    btn.addEventListener('click', () => {
      const q = btn.dataset.quick;
      if (q) void sendChat({ promptText: q });
    });
  }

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
