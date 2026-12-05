// Keep native anchors, history navigation, and reading order intact while scrolling.
const stages = [...document.querySelectorAll('.chapter')];
const markers = [...document.querySelectorAll('.guide-rail [data-stage]')];
let selected = -1;
let scheduled = false;
function locateStage() {
  scheduled = false;
  const readingLine = Math.min(window.innerHeight * 0.38, 320);
  let current = 0;
  for (let index = 1; index < stages.length; index++) {
    if (stages[index].getBoundingClientRect().top > readingLine) break;
    current = index;
  }
  if (current === selected) return;
  selected = current;
  markers.forEach((link, index) => {
    if (index === current) link.setAttribute('aria-current', 'step');
    else link.removeAttribute('aria-current');
    link.parentElement.classList.toggle('traversed', index < current);
    stages[index].toggleAttribute('data-current', index === current);
  });
}
function scheduleUpdate() {
  if (!scheduled) {
    scheduled = true;
    window.requestAnimationFrame(locateStage);
  }
}
window.addEventListener('scroll', scheduleUpdate, {passive:true});
window.addEventListener('resize', scheduleUpdate);
window.addEventListener('pageshow', scheduleUpdate);
document.fonts?.ready.then(scheduleUpdate);
locateStage();
