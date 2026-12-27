// Chat request and streaming UI behavior.

export function createChatUi(context) {
  const {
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
    getCurrentStatus,
    searchProviderSelect,
    state,
  } = context;

  async function sendChat({
    promptText,
    attachmentsOverride = null,
    skipSearch = false,
    forceSearch = false,
    isRetry = false,
  }) {
    if (state.abortController) return;
    showNotice('');

    const model = modelSelect.value;
    if (!model) {
      showNotice('No installed model selected. Open Settings → Models to download one.');
      return;
    }

    if (!state.activeConvId) await createNewChat();
    const requestConvId = state.activeConvId;
    const requestMessages = state.activeMessages;

    let currentAttachments = attachmentsOverride;
    let priorHistory = state.activeMessages.slice();
    if (!isRetry) {
      const useDraftAttachments = attachmentsOverride === null;
      currentAttachments = useDraftAttachments ? state.attachments.slice() : attachmentsOverride.slice();
      const userMsg = {
        role: 'user',
        content: promptText,
        attachments: currentAttachments.map((a) => a.filename),
        attachmentPayloads: currentAttachments,
      };
      state.activeMessages.push(userMsg);
      if (useDraftAttachments) {
        state.attachments = [];
        renderAttachments();
        promptInput.value = '';
        promptInput.style.height = 'auto';
        promptInput.style.overflowY = 'hidden';
      }
    } else {
      priorHistory = state.activeMessages.slice(0, -1);
    }

    const useWebSearch = forceSearch || (!skipSearch && webSearchToggle.checked);
    const offerWebSearch = !skipSearch && webSearchToggle.checked && !forceSearch;
    const needsModelLoad = getCurrentStatus() && getCurrentStatus().activeRuntime !== 'geniex' && getCurrentStatus().loadedModel !== model;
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
    state.activeMessages.push(assistantMsg);
    renderMessages();

    const assistantNode = messagesEl.lastElementChild;
    renderFormattedText(assistantNode._body, initialPlaceholder, copyTextWithFeedback);
    state.abortController = new AbortController();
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
        signal: state.abortController.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      let currentEvent = 'message';
      let receivedDone = false;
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
              name: payload.name || 'web_search',
              query: payload.query || '',
              status: 'running',
              results: [],
              warnings: [],
              error: null,
            });
            renderMessageSteps(assistantNode._stepsWrap, assistantMsg, false);
            if (!assistantMsg.content) {
              const waitText = payload.name === 'open_url' ? 'Reading page…' : 'Searching web…';
              renderFormattedText(assistantNode._body, waitText, copyTextWithFeedback);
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
                name: payload.name || 'web_search',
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
            searchStep.fallbackFrom = payload.fallbackFrom || null;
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
              renderFormattedText(assistantNode._body, thinkToggle.checked ? 'Thinking…' : 'Generating…', copyTextWithFeedback);
            }
            if (stick) messagesEl.scrollTop = messagesEl.scrollHeight;
            syncJumpBottomBtn();
          } else if (currentEvent === 'done') {
            receivedDone = true;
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
                renderFormattedText(assistantNode._body, '', copyTextWithFeedback);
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
              renderFormattedText(assistantNode._body, assistantMsg.content, copyTextWithFeedback, assistantMsg);
              if (assistantNode._copyBtn) assistantNode._copyBtn.classList.remove('hidden');
            }
            if (stick) messagesEl.scrollTop = messagesEl.scrollHeight;
            syncJumpBottomBtn();
          }
        }
      }

      if (!receivedDone && !state.abortController.signal.aborted) {
        assistantMsg.streamIncomplete = true;
        if (!assistantMsg.content) {
          assistantMsg.content = 'Error: The response ended before completion.';
        } else {
          assistantMsg.content += '\n\n_(Response ended before completion.)_';
        }
        assistantMsg.error = true;
        renderFormattedText(assistantNode._body, assistantMsg.content, copyTextWithFeedback, assistantMsg);
      }

      delete assistantMsg._streaming;
      if (!assistantMsg.content) {
        const hasThinking = Boolean(
          assistantMsg.reasoning || assistantMsg.steps.some((s) => s.type === 'thinking' && s.text),
        );
        assistantMsg.content = hasThinking
          ? '(Finished reasoning without a final reply — expand Thinking above or turn Think off.)'
          : '(No response returned by model)';
        renderFormattedText(assistantNode._body, assistantMsg.content, copyTextWithFeedback, assistantMsg);
      }
      if (
        assistantNode._searchAnywayRow
        && assistantMsg.webSearchOffered
        && assistantMsg.usedWebSearch === false
        && !assistantMsg.error
      ) {
        assistantNode._searchAnywayRow.classList.remove('hidden');
      }
      try {
        await persistActiveMessages(promptText, requestConvId, requestMessages);
      } catch (saveErr) {
        // Keep the reply on screen; only the save failed.
        showNotice(`The reply is shown but could not be saved: ${saveErr.message}`);
      }
    } catch (err) {
      delete assistantMsg._streaming;
      if (err.name === 'AbortError') {
        if (!assistantMsg.content) {
          assistantMsg.content = '[Stopped]';
          renderFormattedText(assistantNode._body, assistantMsg.content, copyTextWithFeedback, assistantMsg);
        }
        await persistActiveMessages(promptText, requestConvId, requestMessages).catch(() => {});
      } else {
        assistantMsg.error = true;
        assistantMsg.content = `Error: ${err.message}`;
        renderFormattedText(assistantNode._body, assistantMsg.content, copyTextWithFeedback, assistantMsg);
        showNotice(`Chat error: ${err.message}`);
      }
    } finally {
      state.abortController = null;
      setBusy(false);
      promptInput.focus();
      if (
        getCurrentStatus()
        && (!getCurrentStatus().serverRunning || getCurrentStatus().loadedModel !== model)
      ) {
        void refreshStatusAndInstalled();
      }
    }
  }

  return { sendChat };
}
