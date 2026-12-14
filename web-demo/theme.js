(() => {
  const key = 'flap1-theme';
  const preference = window.matchMedia('(prefers-color-scheme: dark)');
  const root = document.documentElement;
  const browserTheme = () => preference.matches ? 'dark' : 'light';
  let override;
  let control;

  function readOverride() {
    try {
      const theme = localStorage.getItem(key);
      return theme === 'dark' || theme === 'light' ? theme : null;
    } catch {
      return null;
    }
  }

  function render() {
    if (override) root.dataset.theme = override;
    else delete root.dataset.theme;
    if (control) control.setAttribute('aria-checked', String((override ?? browserTheme()) === 'dark'));
  }

  override = readOverride();
  render(); // Apply a saved setting before the stylesheet is loaded.
  preference.addEventListener('change', render);
  window.addEventListener('storage', ({ key: changed }) => {
    if (changed === key || changed === null) { override = readOverride(); render(); }
  });
  document.addEventListener('DOMContentLoaded', () => {
    control = document.getElementById('theme-toggle');
    if (!control) return;
    render();
    control.hidden = false;
    control.addEventListener('click', () => {
      const next = (override ?? browserTheme()) === 'dark' ? 'light' : 'dark';
      override = next === browserTheme() ? null : next;
      try {
        if (override) localStorage.setItem(key, override);
        else localStorage.removeItem(key);
      } catch {
        // The switch still works for this page when storage is blocked.
      }
      render();
    });
  });
})();
