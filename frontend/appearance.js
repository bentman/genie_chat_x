// Appearance preferences for this PC.
// Loaded in <head> without "module" so the choices apply before the first paint.
(() => {
  const KEY = 'genie_chat_x.appearance.v1';
  const DEFAULTS = {
    theme: 'system', genie: 'jade', logo: 'wish', accent: 'teal', textSize: 'md', chatWidth: 'standard',
  };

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
    const genie = document.querySelector('.sidebar-top h1 img');
    const icon = document.querySelector('link[rel="icon"]');
    const show = () => {
      for (const name of Object.keys(DEFAULTS)) {
        form.elements[name].value = prefs[name];
      }
      // Use the local previews as the source for the selected artwork.
      const portrait = form.querySelector('input[name="genie"]:checked + span img');
      const logo = form.querySelector('input[name="logo"]:checked + span img');
      if (portrait && genie.src !== portrait.src) genie.src = portrait.src;
      if (logo && icon.href !== logo.src) icon.href = logo.src;
    };
    const save = () => {
      localStorage.setItem(KEY, JSON.stringify(prefs));
      apply(prefs);
      show();
    };
    show();
    form.addEventListener('change', (e) => {
      prefs[e.target.name] = e.target.value;
      if (e.target.dataset.match) prefs.accent = e.target.dataset.match;
      save();
    });
    document.getElementById('resetAppearanceBtn').addEventListener('click', () => {
      prefs = { ...DEFAULTS };
      save();
    });
  });
})();
