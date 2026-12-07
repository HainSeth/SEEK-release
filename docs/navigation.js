const menu = document.querySelector('.project-nav');
if (menu) {
  document.addEventListener('click', event => {
    if (menu.open && (!menu.contains(event.target) || event.target.closest('a'))) menu.open = false;
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menu.open) {
      menu.open = false;
      menu.querySelector('summary').focus();
    }
  });
}

// Keep the tour's place while a reader visits a technical guide in the same tab.
function updateTourNavigation() {
  const steps = document.querySelectorAll('[data-tour-step]');
  const current = document.querySelector('[data-tour-step][aria-current="step"]');
  const storageKey = 'seek-tour-v1';
  let visited;
  try {
    visited = (sessionStorage.getItem(storageKey) || '').split(',').filter(id => /^[123]$/.test(id));
    if (current) {
      const id = current.dataset.tourStep;
      visited = visited.filter(previous => previous !== id).concat(id);
      sessionStorage.setItem(storageKey, visited.join(','));
    }
  } catch { return; } // The static tour also works when storage is unavailable.

  for (const step of steps) {
    if (step === current || !visited.includes(step.dataset.tourStep)) continue;
    const number = step.querySelector('.step-number');
    const label = step.textContent.trim().slice(1).trim();
    step.classList.add('visited-step');
    step.setAttribute('aria-label', 'Step ' + step.dataset.tourStep + ', ' + label + ', visited');
    number.textContent = '✓';
  }
  if (current || !visited.length) return;

  const pages = {
    1: ['./overview.html', 'The idea'],
    2: ['./tutorial.html?case=three-visits', 'Follow a patient'],
    3: ['./experiments.html?patient=ED-08', 'Ask a forecast question'],
  };
  const [path, title] = pages[visited.at(-1)];
  const href = new URL(path, document.querySelector('a.brand').href).href;
  const start = document.querySelector('[data-tour-start]');
  if (start) {
    start.href = href;
    start.querySelector('span').textContent = 'Resume tour';
    document.querySelector('.tour-intro').textContent = 'Return to step ' + visited.at(-1) + ' · ' + title;
  } else {
    let back = document.querySelector('.tour-return');
    if (!back) {
      back = document.createElement('a');
      back.className = 'wrap tour-return';
      document.querySelector('.site-header').after(back);
    }
    back.href = href;
    back.textContent = '← Return to the tour · ' + title;
  }
}
window.addEventListener('pageshow', updateTourNavigation);
