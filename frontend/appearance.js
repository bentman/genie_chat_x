// Appearance preferences: theme, accent color, text size and chat width.
// Loaded in <head> without "module" so the choices apply before the first paint.
(() => {
  const KEY = 'genie_chat_x.appearance.v1';
  const DEFAULTS = { theme: 'system', accent: 'teal', textSize: 'md', chatWidth: 'standard' };

  function load() {
    try {
      return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || '{}') };
    } catch {
      return { ...DEFAULTS };
    }
  }

  // The stylesheet reads these as data-theme, data-accent, data-text-size and data-chat-width.
  function apply(prefs) {
    Object.assign(document.documentElement.dataset, prefs);
  }

  let prefs = load();
  apply(prefs);

  document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('appearanceForm');
    const show = () => {
      for (const [name, value] of Object.entries(prefs)) {
        const input = form.querySelector(`input[name="${name}"][value="${value}"]`);
        if (input) input.checked = true;
      }
    };
    const save = () => {
      localStorage.setItem(KEY, JSON.stringify(prefs));
      apply(prefs);
    };
    show();
    form.addEventListener('change', (e) => {
      prefs[e.target.name] = e.target.value;
      save();
    });
    document.getElementById('resetAppearanceBtn').addEventListener('click', () => {
      prefs = { ...DEFAULTS };
      save();
      show();
    });
  });
})();
