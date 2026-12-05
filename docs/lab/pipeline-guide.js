// Native anchors own navigation. The scroll listener only updates the scientific
// diagram and, when motion is welcome, a small offset on the two side panels.
const chapters = [...document.querySelectorAll('.chapter')];
const diagram = document.querySelector('.flow-schematic');
const links = new Map([...diagram.querySelectorAll('[data-stage]')].map(link => [link.dataset.stage, link]));
const story = document.querySelector('.pipe-walk');
const connectors = [...story.querySelectorAll('.stage-connectors path')];
const parallax = matchMedia('(min-width: 61rem) and (min-height: 34rem) and (prefers-reduced-motion: no-preference)');
let activeStage = '';
let pending = false;

// Draw the current chapter's two callouts in story coordinates. The paths
// stay in the column gutters and never intercept a link or an anchor jump.
function connectStage(section, link, height) {
  const bounds = story.getBoundingClientRect();
  const node = link.getBoundingClientRect();
  const copy = section.querySelector('h2').getBoundingClientRect();
  const visual = section.querySelector('.stage-figure').getBoundingClientRect();
  [copy, visual].forEach((box, index) => {
    const left = box.right < node.left;
    const endY = box.top + box.height / 2;
    if (endY < 0 || endY > height) {
      connectors[index].removeAttribute('d');
      return;
    }
    const x = (left ? node.left : node.right) - bounds.left;
    const endX = (left ? box.right + 5 : box.left - 5) - bounds.left;
    const y = node.top + node.height / 2 - bounds.top;
    const targetY = endY - bounds.top;
    const bendX = (x + endX) / 2;
    connectors[index].setAttribute('d', `M${x} ${y} C${bendX} ${y} ${bendX} ${targetY} ${endX} ${targetY}`);
  });
}

function paint() {
  pending = false;
  const height = window.innerHeight;
  const readingLine = height * .47;
  const positions = chapters.map(chapter => chapter.getBoundingClientRect());
  let index = 0;
  for (let i = 1; i < positions.length; i++) {
    if (positions[i].top > readingLine) break;
    index = i;
  }
  if (activeStage !== chapters[index].id) {
    links.get(activeStage)?.removeAttribute('aria-current');
    activeStage = chapters[index].id;
    links.get(activeStage).setAttribute('aria-current', 'step');
    diagram.style.setProperty('--seen', `${(index + .5) / chapters.length * 100}%`);
  }
  if (!parallax.matches) return;
  connectStage(chapters[index], links.get(activeStage), height);
  positions.forEach((box, i) => {
    if (box.bottom < 0 || box.top > height) return;
    const offset = Math.max(-1, Math.min(1, (box.top + box.height / 2 - height / 2) / height));
    chapters[i].style.setProperty('--approach', `${(25 * Math.max(0, offset)).toFixed(2)}px`);
    chapters[i].style.setProperty('--lift', `${(16 * offset).toFixed(2)}px`);
  });
}

function schedule() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(paint);
}
window.addEventListener('scroll', schedule, { passive: true });
window.addEventListener('resize', schedule);
window.addEventListener('pageshow', schedule);
window.addEventListener('hashchange', schedule);
parallax.addEventListener('change', schedule);
document.fonts?.ready.then(schedule);
paint();
