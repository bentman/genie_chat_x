function _citationMap(msg) {
  if (!msg || msg.role !== 'assistant') return null;
  const searched = msg.webSearchOffered
    || (Array.isArray(msg.steps) && msg.steps.some((s) => s && s.type === 'search'));
  if (!searched) return null;
  const map = new Map();
  (Array.isArray(msg.sources) ? msg.sources : []).forEach((src, i) => {
    if (src && typeof src.url === 'string' && /^https?:\/\//.test(src.url)) {
      map.set(Number(src.citationIndex || (i + 1)), src);
    }
  });
  return map;
}

function appendCitation(parent, tok, citeMap) {
  const num = Number(tok.slice(1, -1));
  const src = citeMap ? citeMap.get(num) : null;
  if (!citeMap) {
    parent.appendChild(document.createTextNode(tok));
  } else if (src) {
    const a = document.createElement('a');
    a.className = 'cite-ref';
    a.href = src.url;
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
    a.title = src.title || src.url;
    a.textContent = tok;
    parent.appendChild(a);
  } else {
    const span = document.createElement('span');
    span.className = 'cite-missing';
    span.title = 'No source with this number';
    span.textContent = `[${num}?]`;
    parent.appendChild(span);
  }
}

function appendInlineFormatted(parent, text, citeMap = null) {
  const re = /(\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|(?<!\w)\[\d{1,3}\]|https?:\/\/[^\s<>()]+|`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
  let last = 0;
  let match;
  while ((match = re.exec(text)) !== null) {
    if (match.index > last) {
      parent.appendChild(document.createTextNode(text.slice(last, match.index)));
    }
    const tok = match[0];
    if (/^\[\d{1,3}\]$/.test(tok)) {
      appendCitation(parent, tok, citeMap);
    } else if (tok.startsWith('[') && tok.includes('](')) {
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

export function renderFormattedText(container, text, copyTextWithFeedback, citeFrom = null) {
  container.innerHTML = '';
  const citeMap = _citationMap(citeFrom);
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
        appendInlineFormatted(th, h, citeMap);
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
          appendInlineFormatted(td, cell, citeMap);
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
      appendInlineFormatted(hEl, heading[2], citeMap);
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
      appendInlineFormatted(li, (ulMatch || olMatch)[1], citeMap);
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
    appendInlineFormatted(lineDiv, rawLine, citeMap);
    container.appendChild(lineDiv);
  }

  closeCodeBlock();
}

export function renderSources(container, sources) {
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

export function normalizeMessageSteps(msg) {
  if (Array.isArray(msg.steps) && msg.steps.length > 0) return msg.steps;
  if (msg.reasoning) return [{ type: 'thinking', stepIndex: 0, text: msg.reasoning }];
  return [];
}

export function renderMessageSteps(stepsWrap, msg, openLastThinking = false) {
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
      const viaFallback = step.fallbackFrom ? ' — sent to DuckDuckGo because the chosen search found nothing' : '';
      if (step.name === 'open_url') {
        if (step.status === 'running') summary.textContent = `Reading page: ${qText}…`;
        else if (step.status === 'error') summary.textContent = `Could not read page: ${qText}`;
        else summary.textContent = `Read page: ${qText}`;
      } else if (step.status === 'running') {
        summary.textContent = `Searching web: "${qText}"…`;
      } else if (step.status === 'error') {
        summary.textContent = `Web search failed: "${qText}"`;
      } else {
        const hitCount = Array.isArray(step.results) ? step.results.length : 0;
        summary.textContent = `Searched web: "${qText}" (${hitCount} result${hitCount === 1 ? '' : 's'})${viaFallback}`;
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

export function formatStatsText(stats) {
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
