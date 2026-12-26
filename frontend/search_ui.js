// Web search consent and provider settings UI.

export function createSearchUi(context) {
  const {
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
    privacyLine,
  } = context;

  async function loadSearchConfig() {
    try {
      const cfg = await apiJson('/api/search/config');
      cfgDefaultProvider.value = cfg.defaultProvider || 'duckduckgo';
      searchProviderSelect.value = cfg.defaultProvider || 'duckduckgo';
      searchTestProvider.value = cfg.defaultProvider || 'duckduckgo';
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
        cfgTavilyKey.placeholder = 'Required for api.tavily.com';
        clearTavilyKeyBtn.classList.add('hidden');
      }
      syncSearchProviderVisibility();
    } catch (err) {
      searchSaveStatus.textContent = err.message;
    }
  }

  function syncSearchProviderVisibility() {
    const on = webSearchToggle.checked;
    searchProviderSelect.classList.toggle('hidden', !on);
    const picked = searchProviderSelect.selectedOptions[0]?.textContent || 'the search provider';
    const provider = picked.replace(/\s*\(.*\)$/, '');
    const wiki = cfgIncludeWiki.checked ? ' and Wikipedia' : '';
    privacyLine.classList.toggle('sends', on);
    privacyLine.textContent = on
      ? `Web search is on. A filtered query may be sent to ${provider}${wiki}, and result pages may be opened.`
      : 'Web search is off. This chat stays on your PC.';
  }

  webSearchToggle.checked = localStorage.getItem(SEARCH_KEY) === 'true';
  syncSearchProviderVisibility();
  webSearchToggle.addEventListener('change', () => {
    localStorage.setItem(SEARCH_KEY, String(webSearchToggle.checked));
    syncSearchProviderVisibility();
  });

  searchProviderSelect.addEventListener('change', async () => {
    syncSearchProviderVisibility();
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

  return { loadSearchConfig };
}
