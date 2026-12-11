const displays = [];

for (const expression of document.querySelectorAll('[data-tex], [data-display-tex]')) {
  const displayMode = expression.hasAttribute('data-display-tex');
  const source = expression.dataset.tex || expression.textContent.trim();
  if (!window.katex) break;

  window.katex.render(source, expression, { displayMode, throwOnError: false });
  if (displayMode && expression.closest('.equation')) displays.push(expression);
}

// Add a keyboard stop only when an equation can scroll horizontally.
if ('ResizeObserver' in window) {
  const observer = new ResizeObserver(entries => {
    for (const { target } of entries) {
      const scroller = target.closest('.equation');
      if (scroller.scrollWidth > scroller.clientWidth) scroller.tabIndex = 0;
      else scroller.removeAttribute('tabindex');
    }
  });
  for (const display of displays) {
    observer.observe(display);
    observer.observe(display.closest('.equation'));
  }
}
