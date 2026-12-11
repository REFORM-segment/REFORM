const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

for (const carousel of document.querySelectorAll('[data-carousel]')) {
  const track = carousel.querySelector('[data-track]');
  const slides = Array.from(track.querySelectorAll('[data-slide]'));
  const controls = carousel.querySelector('[data-controls]');
  const dotsContainer = controls.querySelector('[data-dots]');
  const position = controls.querySelector('[data-position]');
  const item = carousel.dataset.item;
  const count = slides.length;
  let active = 0;
  let pending = null;
  let scrollTimer;
  let width = track.clientWidth;

  const dots = slides.map((slide, index) => {
    const dot = document.createElement('button');
    dot.className = 'carousel-dot';
    dot.type = 'button';
    dot.setAttribute('aria-label', `Show ${item} ${index + 1} of ${count}, ${slide.dataset.slideName}`);
    dot.setAttribute('aria-controls', track.id);
    dot.addEventListener('click', () => show(index));
    dotsContainer.append(dot);
    return dot;
  });

  function showPosition(index) {
    active = index;
    const text = `${index + 1} of ${count}`;
    if (position.textContent !== text) position.textContent = text;

    slides.forEach((slide, i) => {
      const selected = i === index;
      if (!selected && slide.contains(document.activeElement)) track.focus({preventScroll: true});
      slide.inert = !selected;
      dots[i].tabIndex = selected ? 0 : -1;
      if (selected) dots[i].setAttribute('aria-current', 'true');
      else dots[i].removeAttribute('aria-current');
    });
  }

  function settle() {
    clearTimeout(scrollTimer);
    const slideWidth = slides[0].getBoundingClientRect().width;
    if (!slideWidth) return;
    const index = Math.max(0, Math.min(count - 1, Math.round(track.scrollLeft / slideWidth)));
    pending = null;
    showPosition(index);
  }

  function show(index, animate = true) {
    const slideWidth = slides[0].getBoundingClientRect().width;
    const distance = Math.abs(index - track.scrollLeft / slideWidth);
    const smooth = animate && !reducedMotion.matches && distance > 0.01 && distance < 1.1;
    pending = index;
    track.scrollTo({left: index * slideWidth, behavior: smooth ? 'smooth' : 'auto'});
    if (!smooth) settle();
  }

  function step(direction) {
    show(((pending ?? active) + direction + count) % count);
  }

  track.addEventListener('scroll', () => {
    clearTimeout(scrollTimer);
    scrollTimer = setTimeout(settle, 140);
  }, {passive: true});
  track.addEventListener('scrollend', settle);
  controls.querySelector('[data-previous]').addEventListener('click', () => step(-1));
  controls.querySelector('[data-next]').addEventListener('click', () => step(1));

  carousel.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const index = pending ?? active;
    const targets = {ArrowLeft: (index - 1 + count) % count, ArrowRight: (index + 1) % count, Home: 0, End: count - 1};
    const target = targets[event.key];
    if (target === undefined) return;
    event.preventDefault();
    show(target, false);
    if (dotsContainer.contains(event.target)) dots[target].focus({preventScroll: true});
  });

  new ResizeObserver(() => {
    if (track.clientWidth === width) return;
    width = track.clientWidth;
    track.scrollTo({left: active * slides[0].getBoundingClientRect().width, behavior: 'auto'});
    settle();
  }).observe(track);

  carousel.dataset.ready = '';
  controls.hidden = false;
  settle();
}

function revealFragment(fragment, scroll = false) {
  let id;
  try {
    id = decodeURIComponent(fragment.slice(1));
  } catch {
    return;
  }
  const target = document.getElementById(id);
  if (!target) return;

  let opened = false;
  for (let details = target.closest('details'); details; details = details.parentElement.closest('details')) {
    if (!details.open) {
      details.open = true;
      opened = true;
    }
  }
  if (opened && scroll) target.scrollIntoView();
}

document.addEventListener('click', event => {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  const link = event.target.closest('a[href^="#"]');
  if (link) revealFragment(link.hash);
});
window.addEventListener('hashchange', () => revealFragment(window.location.hash, true));
revealFragment(window.location.hash, true);
