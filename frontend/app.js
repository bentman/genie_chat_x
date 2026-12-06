(() => {
  const BOOT = window.__GENIE_CHAT_X__ || {};
  const TOKEN = BOOT.token || '';
  const MODEL_KEY = 'genie_chat_x.model.v1';
  const SEARCH_KEY = 'genie_chat_x.search.v1';
  const THINK_KEY = 'genie_chat_x.think.v1';

  const statusDot = document.getElementById('statusDot');
  const statusText = document.getElementById('statusText');
  const startGeniexBtn = document.getElementById('startGeniexBtn');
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
  const convList = document.getElementById('convList');
  const dropTarget = document.getElementById('dropTarget');
  const dropOverlay = document.getElementById('dropOverlay');
  const messagesEl = document.getElementById('messages');
  const emptyStateEl = document.getElementById('emptyState');
  const noticeBanner = document.getElementById('noticeBanner');
  const noticeText = document.getElementById('noticeText');
  const continueNoSearchBtn = document.getElementById('continueNoSearchBtn');

  const attachmentsBar = document.getElementById('attachmentsBar');
  const quickActions = document.getElementById('quickActions');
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
  const installedList = document.getElementById('installedList');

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
  const localImportForm = document.getElementById('localImportForm');
  const localNameInput = document.getElementById('localNameInput');
  const localPathInput = document.getElementById('localPathInput');
  const localTypeSelect = document.getElementById('localTypeSelect');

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
  let activePullTimer = null;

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

  function showNotice(message, allowContinueNoSearch = false, retryPayload = null) {
    if (!message) {
      noticeBanner.classList.add('hidden');
      continueNoSearchBtn.classList.add('hidden');
      noticeText.textContent = '';
      pendingRetryPrompt = null;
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

  function appendInlineFormatted(parent, text) {
    const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let last = 0;
    let match;
    while ((match = re.exec(text)) !== null) {
      if (match.index > last) {
        parent.appendChild(document.createTextNode(text.slice(last, match.index)));
      }
      const tok = match[0];
      if (tok.startsWith('**') && tok.endsWith('**')) {
        const el = document.createElement('strong');
        el.textContent = tok.slice(2, -2);
        parent.appendChild(el);
      } else {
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

  function renderFormattedText(container, text) {
    container.innerHTML = '';
    const value = String(text || '');
    if (!value) return;

    const lines = value.split('\n');
    let listEl = null;
    let codeEl = null;

    for (const rawLine of lines) {
      if (rawLine.trim().startsWith('```')) {
        listEl = null;
        if (!codeEl) {
          const pre = document.createElement('pre');
          codeEl = document.createElement('code');
          pre.appendChild(codeEl);
          container.appendChild(pre);
        } else {
          codeEl = null;
        }
        continue;
      }

      if (codeEl) {
        codeEl.textContent += (codeEl.textContent ? '\n' : '') + rawLine;
        continue;
      }

      const bullet = rawLine.match(/^\s*[-*]\s+(.+)$/);
      if (bullet) {
        if (!listEl) {
          listEl = document.createElement('ul');
          container.appendChild(listEl);
        }
        const li = document.createElement('li');
        appendInlineFormatted(li, bullet[1]);
        listEl.appendChild(li);
        continue;
      }

      listEl = null;
      if (!rawLine.trim()) {
        container.appendChild(document.createElement('br'));
        continue;
      }
      const lineDiv = document.createElement('div');
      appendInlineFormatted(lineDiv, rawLine);
      container.appendChild(lineDiv);
    }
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
      a.textContent = `[${i + 1}] ${src.title || src.url}`;
      container.appendChild(a);
    }
  }

  function createMessageNode(msg) {
    const article = document.createElement('article');
    article.className = `msg ${msg.role === 'user' ? 'msg-user' : 'msg-assistant'}`;

    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    meta.textContent = msg.role === 'user' ? 'You' : (msg.model || 'GenieX');
    article.appendChild(meta);

    if (Array.isArray(msg.attachments) && msg.attachments.length > 0) {
      const attWrap = document.createElement('div');
      attWrap.className = 'msg-attachments';
      for (const name of msg.attachments) {
        const tag = document.createElement('span');
        tag.className = 'msg-file-tag';
        tag.textContent = name;
        attWrap.appendChild(tag);
      }
      article.appendChild(attWrap);
    }

    if (msg.role === 'assistant') {
      const details = document.createElement('details');
      details.className = msg.reasoning ? 'thinking-box' : 'thinking-box hidden';
      const summary = document.createElement('summary');
      summary.textContent = 'Thinking';
      const tBody = document.createElement('div');
      tBody.className = 'thinking-body';
      tBody.textContent = msg.reasoning || '';
      details.append(summary, tBody);
      article.appendChild(details);
      article._thinkingDetails = details;
      article._thinkingBody = tBody;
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
  }

  function renderAttachments() {
    attachmentsBar.innerHTML = '';
    if (attachments.length === 0) {
      attachmentsBar.classList.add('hidden');
      quickActions.classList.add('hidden');
      return;
    }
    attachmentsBar.classList.remove('hidden');
    quickActions.classList.remove('hidden');

    for (let i = 0; i < attachments.length; i += 1) {
      const a = attachments[i];
      const chip = document.createElement('span');
      chip.className = 'file-chip';
      const lbl = document.createElement('span');
      const k = `${Math.max(1, Math.round(a.returnedChars / 100) / 10)}k chars`;
      lbl.textContent = a.truncated ? `${a.filename} (${k}, pre-truncated)` : `${a.filename} (${k})`;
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
  }

  function renderConversations() {
    convList.innerHTML = '';
    for (const c of conversations) {
      const row = document.createElement('div');
      row.className = `conv-item${c.id === activeConvId ? ' active' : ''}`;
      row.addEventListener('click', () => { void selectConversation(c.id); });

      const title = document.createElement('span');
      title.className = 'conv-title';
      title.textContent = c.title || 'New Chat';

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
    if (conv.model && [...modelSelect.options].some((o) => o.value === conv.model)) {
      modelSelect.value = conv.model;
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

  async function refreshStatusAndInstalled() {
    try {
      const status = await apiJson('/api/status');
      statusDot.classList.remove('online', 'offline');
      if (status.serverRunning) {
        statusDot.classList.add('online');
        statusText.textContent = `GenieX Connected (${status.cliVersion || 'ready'})`;
        startGeniexBtn.classList.add('hidden');
      } else {
        statusDot.classList.add('offline');
        statusText.textContent = status.geniexInstalled ? 'GenieX Offline' : 'GenieX Not Installed';
        startGeniexBtn.classList.toggle('hidden', !status.geniexInstalled);
      }

      if (status.memory && status.disk) {
        hostStatsText.textContent =
          `Available RAM: ${formatGiB(status.memory.availBytes)} / ${formatGiB(status.memory.totalBytes)} • ` +
          `Free Disk: ${formatGiB(status.disk.freeBytes)}`;
      }

      const instData = await apiJson('/api/models/installed');
      const installed = instData.models || [];
      renderInstalledTable(installed);

      const choices = [];
      for (const m of installed) {
        const precs = Array.isArray(m.precisions) && m.precisions.length ? m.precisions : [''];
        for (const p of precs) {
          choices.push(p ? `${m.name}:${p}` : m.name);
        }
      }

      const savedModel = localStorage.getItem(MODEL_KEY);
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

  async function sendChat({ promptText, attachmentsOverride = null, skipSearch = false, isRetry = false }) {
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
      currentAttachments = attachments.slice();
      const userMsg = {
        role: 'user',
        content: promptText,
        attachments: currentAttachments.map((a) => a.filename),
        attachmentPayloads: currentAttachments,
      };
      activeMessages.push(userMsg);
      attachments = [];
      renderAttachments();
      promptInput.value = '';
      promptInput.style.height = 'auto';
    } else {
      priorHistory = activeMessages.slice(0, -1);
    }

    const assistantMsg = {
      role: 'assistant',
      model,
      content: (!skipSearch && webSearchToggle.checked) ? 'Searching web…' : 'Thinking…',
      reasoning: '',
      sources: [],
      disclosures: [],
      error: false,
    };
    activeMessages.push(assistantMsg);
    renderMessages();

    const assistantNode = messagesEl.lastElementChild;
    abortController = new AbortController();
    setBusy(true);

    let searchContext = '';
    try {
      if (!skipSearch && webSearchToggle.checked) {
        try {
          const searchData = await apiJson('/api/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              query: promptText,
              provider: searchProviderSelect.value || undefined,
            }),
            signal: abortController.signal,
          });
          assistantMsg.sources = Array.isArray(searchData.results) ? searchData.results : [];
          searchContext = searchData.contextText || '';
          renderSources(assistantNode._sourcesWrap, assistantMsg.sources);
          if (Array.isArray(searchData.warnings) && searchData.warnings.length > 0) {
            showNotice(`Search warning: ${searchData.warnings.join('; ')}`);
          }
        } catch (searchErr) {
          if (searchErr.name === 'AbortError') throw searchErr;
          activeMessages.pop();
          if (!isRetry) activeMessages.pop();
          renderMessages();
          showNotice(`Web search failed: ${searchErr.message}`, true, {
            promptText,
            attachmentsOverride: currentAttachments,
            skipSearch: true,
          });
          return;
        }
      }

      assistantMsg.content = '';
      renderFormattedText(assistantNode._body, 'Generating…');

      const res = await apiFetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model,
          prompt: promptText,
          history: priorHistory,
          attachments: currentAttachments || [],
          searchContext,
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

          if (currentEvent === 'budget' && Array.isArray(payload.disclosures)) {
            assistantMsg.disclosures = payload.disclosures;
            assistantNode._disclosure.textContent = payload.disclosures.join(' ');
            assistantNode._disclosure.classList.remove('hidden');
          } else if (currentEvent === 'delta') {
            if (payload.reasoning) {
              if (!assistantMsg.content) {
                renderFormattedText(assistantNode._body, '');
                assistantNode._thinkingDetails.open = true;
              }
              assistantMsg.reasoning += payload.reasoning;
              assistantNode._thinkingDetails.classList.remove('hidden');
              assistantNode._thinkingBody.textContent = assistantMsg.reasoning;
            }
            if (payload.content) {
              assistantMsg.content += payload.content;
              renderFormattedText(assistantNode._body, assistantMsg.content);
            }
            messagesEl.scrollTop = messagesEl.scrollHeight;
          }
        }
      }

      if (!assistantMsg.content) {
        assistantMsg.content = assistantMsg.reasoning
          ? '(Finished reasoning without a final reply — expand Thinking above or turn Think off.)'
          : '(No response returned by model)';
        renderFormattedText(assistantNode._body, assistantMsg.content);
      }
      await persistActiveMessages(promptText);
    } catch (err) {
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

  function renderInstalledTable(models) {
    installedList.innerHTML = '';
    if (!models.length) {
      installedList.textContent = 'No models installed yet.';
      return;
    }
    const table = document.createElement('table');
    table.innerHTML = '<thead><tr><th>Model</th><th>Runtime</th><th>Type</th><th>Precisions</th><th>Size</th><th>Actions</th></tr></thead>';
    const tbody = document.createElement('tbody');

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
        const target = `${m.name}:${p}`;
        const useBtn = document.createElement('button');
        useBtn.type = 'button';
        useBtn.className = 'btn btn-secondary btn-sm';
        useBtn.textContent = `Use ${p}`;
        useBtn.addEventListener('click', () => {
          modelSelect.value = target;
          localStorage.setItem(MODEL_KEY, target);
          switchTab('chat');
        });

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'btn btn-danger btn-sm';
        delBtn.textContent = `Delete ${p}`;
        delBtn.style.marginLeft = '6px';
        delBtn.addEventListener('click', async () => {
          if (!window.confirm(`Delete variant '${target}' from GenieX cache?`)) return;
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
        tdAct.append(useBtn, delBtn);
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
        : 'Compatibility and conservative RAM fit are shown separately below. Q4_0 is recommended as the starting point for Hexagon NPU.';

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
          void startPull({ model: data.repo, precision: v.precision, modelHub: 'hf' });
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
    chatView.classList.toggle('hidden', !isChat);
    modelsView.classList.toggle('hidden', !isModels);
    searchView.classList.toggle('hidden', !isSearch);
    if (isModels) {
      void refreshStatusAndInstalled();
      void loadAihubList();
    } else if (isSearch) {
      void loadSearchConfig();
    }
  }

  function switchHubTab(hub) {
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
    void refreshStatusAndInstalled();
    void loadAihubList();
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
    if (!window.confirm('Quit genie_chat_x and stop any GenieX server started by this app?')) return;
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
    void startPull({
      model: localNameInput.value.trim(),
      localPath: localPathInput.value.trim(),
      modelType: localTypeSelect.value,
      modelHub: 'localfs',
    });
  });

  modelSelect.addEventListener('change', () => {
    localStorage.setItem(MODEL_KEY, modelSelect.value);
  });

  webSearchToggle.checked = localStorage.getItem(SEARCH_KEY) === 'true';
  webSearchToggle.addEventListener('change', () => {
    localStorage.setItem(SEARCH_KEY, String(webSearchToggle.checked));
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
    localStorage.setItem(THINK_KEY, String(thinkToggle.checked));
  });

  newChatBtn.addEventListener('click', () => void createNewChat());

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

  void refreshStatusAndInstalled().then(() => Promise.all([loadConversations(), loadSearchConfig()]));
})();
