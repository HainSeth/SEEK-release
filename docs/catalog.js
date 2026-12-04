const filters = document.querySelector(".catalog-filters");
const list = document.getElementById("catalog-list");

if (filters && list) {
  const buttons = [...filters.querySelectorAll("button[data-filter]")];
  const items = [...list.querySelectorAll("li[data-category]")];
  const status = document.getElementById("catalog-status");

  function selectCategory(category) {
    const selected = buttons.find(button => button.dataset.filter === category);
    if (!selected) return;

    let visible = 0;
    for (const item of items) {
      item.hidden = category !== "all" && item.dataset.category !== category;
      if (!item.hidden) visible += 1;
    }
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button === selected));
    }
    if (status) status.textContent = `Showing ${visible} of ${items.length} release components.`;
  }

  for (const button of buttons) {
    button.addEventListener("click", () => selectCategory(button.dataset.filter));
  }
  selectCategory("models");
  filters.hidden = false;
}
