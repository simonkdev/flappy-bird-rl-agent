(() => {
  const preference = window.matchMedia('(prefers-color-scheme: dark)');
  const root = document.documentElement;
  const control = document.getElementById('theme-toggle');
  if (!control) return;
  const browserTheme = () => preference.matches ? 'dark' : 'light';
  let override = null;

  function render() {
    if (override) root.dataset.theme = override;
    else delete root.dataset.theme;
    control.setAttribute('aria-checked', String((override ?? browserTheme()) === 'dark'));
  }

  control.addEventListener('click', () => {
    const next = (override ?? browserTheme()) === 'dark' ? 'light' : 'dark';
    override = next === browserTheme() ? null : next;
    render();
  });
  const followBrowser = () => { override = null; render(); };
  if (preference.addEventListener) preference.addEventListener('change', followBrowser);
  else preference.addListener(followBrowser);

  render();
  control.hidden = false;
})();
