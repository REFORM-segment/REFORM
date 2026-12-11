function setupFigureViewer(dialog, link) {
  const stage = dialog.querySelector('.viewer-stage');
  const preview = link.querySelector('img');
  const image = preview.cloneNode();
  const imageWidth = Number(image.getAttribute('width'));
  const imageHeight = Number(image.getAttribute('height'));
  const zoomIn = dialog.querySelector('[data-zoom-in]');
  const zoomOut = dialog.querySelector('[data-zoom-out]');
  const level = dialog.querySelector('output');
  const pointers = new Map();
  const maxScale = 2.5;
  const step = 1.4;
  let width, height, fitScale, scale, left, top;

  stage.append(image);
  link.setAttribute('aria-haspopup', 'dialog');
  link.setAttribute('aria-controls', dialog.id);

  function measure() {
    width = stage.clientWidth;
    height = stage.clientHeight;
    fitScale = Math.min(width / imageWidth, height / imageHeight, maxScale);
  }

  function bound(offset, space) {
    // Center a short edge, or stop panning when the opposite edge comes into view.
    return space >= 0 ? space / 2 : Math.max(space, Math.min(0, offset));
  }

  function place(x, y) {
    left = bound(x, width - imageWidth * scale);
    top = bound(y, height - imageHeight * scale);
    image.style.transform = `translate(${left}px, ${top}px) scale(${scale})`;
  }

  function center() {
    return { x: width / 2, y: height / 2 };
  }

  // Keep the same image detail under the pointer or moving pinch midpoint.
  function zoom(nextScale, from = center(), to = from) {
    const previous = scale;
    scale = Math.max(fitScale, Math.min(maxScale, nextScale));
    place(to.x - (from.x - left) * scale / previous, to.y - (from.y - top) * scale / previous);
    const percent = Math.round(scale * 100) + '%';
    if (level.value !== percent) level.value = percent;
    if ((scale === maxScale && document.activeElement === zoomIn) ||
        (scale === fitScale && document.activeElement === zoomOut)) {
      stage.focus({ preventScroll: true });
    }
    zoomIn.disabled = scale === maxScale;
    zoomOut.disabled = scale === fitScale;
  }

  link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const rect = preview.getBoundingClientRect();
    const targeted = event.detail > 0 && event.target === preview;
    const x = targeted ? (event.clientX - rect.left) / rect.width : .5;
    const y = targeted ? (event.clientY - rect.top) / rect.height : .3;
    dialog.showModal();
    measure();
    scale = 1;
    left = top = 0;
    zoom(Math.max(.75, fitScale * 1.25), { x: x * imageWidth, y: y * imageHeight }, center());
  });

  dialog.querySelector('[data-close]').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    pointers.clear();
    link.focus({ preventScroll: true });
  });
  zoomIn.addEventListener('click', () => zoom(scale * step));
  zoomOut.addEventListener('click', () => zoom(scale / step));
  dialog.querySelector('[data-fit]').addEventListener('click', () => zoom(fitScale));

  dialog.addEventListener('keydown', event => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    switch (event.key) {
      case '+':
      case '=': zoom(scale * step); break;
      case '-': zoom(scale / step); break;
      case '0': zoom(fitScale); break;
      case 'ArrowLeft': place(left + 60, top); break;
      case 'ArrowRight': place(left - 60, top); break;
      case 'ArrowUp': place(left, top + 60); break;
      case 'ArrowDown': place(left, top - 60); break;
      default: return;
    }
    event.preventDefault();
  });

  function point(event) {
    const rect = stage.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }

  stage.addEventListener('wheel', event => {
    event.preventDefault();
    const delta = event.deltaMode === 0 ? event.deltaY : event.deltaY * 16;
    zoom(scale * Math.exp(-delta * .002), point(event));
  }, { passive: false });

  stage.addEventListener('dblclick', event => {
    zoom(scale >= 1 ? fitScale : 1, point(event));
  });

  function gesture() {
    const [a, b = a] = pointers.values();
    return {
      x: (a.x + b.x) / 2,
      y: (a.y + b.y) / 2,
      distance: Math.hypot(a.x - b.x, a.y - b.y)
    };
  }

  stage.addEventListener('pointerdown', event => {
    if (event.button !== 0 || pointers.size === 2) return;
    stage.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, point(event));
  });
  stage.addEventListener('pointermove', event => {
    if (!pointers.has(event.pointerId)) return;
    const before = gesture();
    pointers.set(event.pointerId, point(event));
    const after = gesture();
    if (before.distance && after.distance) {
      zoom(scale * after.distance / before.distance, before, after);
    } else {
      place(left + after.x - before.x, top + after.y - before.y);
    }
  });
  stage.addEventListener('lostpointercapture', event => pointers.delete(event.pointerId));

  new ResizeObserver(() => {
    if (!dialog.open || (width === stage.clientWidth && height === stage.clientHeight)) return;
    const previousCenter = center();
    const fitted = scale === fitScale;
    measure();
    zoom(fitted ? fitScale : scale, previousCenter, center());
  }).observe(stage);
}

const figureViewer = document.getElementById('figure-viewer');
if (figureViewer?.showModal && 'ResizeObserver' in window) {
  setupFigureViewer(figureViewer, document.getElementById('pipeline-link'));
}
