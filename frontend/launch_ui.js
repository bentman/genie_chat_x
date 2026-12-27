// Coding agents: shows the command for each agent, and closes this window safely when one starts.
export function createLaunchUi({ apiJson, modelSelect, copyTextWithFeedback, showNotice, getBusyReason }) {
  const openBtn = document.getElementById('codingAgentsBtn');
  const dialog = document.getElementById('codingAgentsDialog');
  const modelText = document.getElementById('codingAgentsModel');
  const list = document.getElementById('codingAgentsList');
  const windowId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;

  const post = (path, body) => apiJson(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  function rememberModel() {
    if (modelSelect.value) void post('/api/launch/selection', { model: modelSelect.value }).catch(() => {});
  }

  function agentRow(agent) {
    const row = document.createElement('div');
    row.className = 'agent-row';
    const head = document.createElement('div');
    head.className = 'agent-row-head';
    const name = document.createElement('strong');
    name.textContent = agent.installed ? agent.label : `${agent.label} (not installed)`;
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn btn-secondary btn-sm';
    copyBtn.textContent = 'Copy';
    copyBtn.setAttribute('aria-label', `Copy the ${agent.label} command`);
    copyBtn.addEventListener('click', () => void copyTextWithFeedback(agent.command, copyBtn));
    head.append(name, copyBtn);
    const command = document.createElement('code');
    command.textContent = agent.command;
    row.append(head, command);
    return row;
  }

  openBtn.addEventListener('click', async () => {
    const model = modelSelect.value;
    rememberModel();
    try {
      const data = await apiJson(`/api/launch/commands?model=${encodeURIComponent(model)}`);
      modelText.textContent = model || 'No model is installed yet. Add one in Settings → Models first.';
      list.replaceChildren(...(model ? data.agents.map(agentRow) : []));
      dialog.showModal();
    } catch (err) {
      showNotice(err.message);
    }
  });
  modelSelect.addEventListener('change', rememberModel);

  // The request waits on the server, so this costs nothing while no agent is starting.
  async function listen() {
    for (;;) {
      try {
        const { state } = await apiJson(`/api/launch/wait?window=${encodeURIComponent(windowId)}`);
        if (state === 'asking') {
          await post('/api/launch/answer', { window: windowId, busy: getBusyReason() });
        } else if (state === 'closing') {
          showNotice('GenieChatX has closed so a coding agent can use the model. You can close this window.');
          window.close();
          return;
        }
      } catch {
        await new Promise((resolve) => { setTimeout(resolve, 5000); });
      }
    }
  }
  void listen();
}
