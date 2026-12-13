import { mountAllWidgets } from "./widgets.js";

// Theme switcher (matches hotkernels/docsite)
const btn = document.querySelector(".theme-toggle");
if (btn) {
  btn.addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (_) {}
  });
}

// Copy buttons on every pre.code block
document.querySelectorAll("pre.code").forEach((pre) => {
  if (pre.querySelector(".copy")) return;
  const b = document.createElement("button");
  b.type = "button";
  b.className = "copy";
  b.textContent = "Copy";
  b.addEventListener("click", async () => {
    const code = pre.querySelector("code");
    const text = (code ? code.textContent : pre.textContent) || "";
    try {
      await navigator.clipboard.writeText(text.trimEnd());
      b.textContent = "Copied";
      setTimeout(() => { b.textContent = "Copy"; }, 1400);
    } catch (_) {
      b.textContent = "Error";
    }
  });
  pre.appendChild(b);
});

// Active-section highlighting in the right-hand TOC
const tocLinks = Array.from(document.querySelectorAll(".toc a[href^='#']"));
if (tocLinks.length > 0) {
  const headings = tocLinks
    .map((a) => document.getElementById(a.getAttribute("href").slice(1)))
    .filter(Boolean);
  const onScroll = () => {
    let activeId = headings[0]?.id;
    const y = window.scrollY + 120;
    for (const h of headings) {
      if (h.offsetTop <= y) activeId = h.id;
    }
    tocLinks.forEach((a) => {
      a.classList.toggle("active", a.getAttribute("href") === `#${activeId}`);
    });
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

mountAllWidgets();
