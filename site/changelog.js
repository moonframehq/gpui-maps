// The Changelog page: fetches CHANGELOG.md (copied next to this page when
// the site is built) and renders the small Markdown subset it uses:
// headings, paragraphs, nested lists, fenced code, `code`, **bold** and
// [links](url). Everything is escaped before the inline marks are applied.
(() => {
  const out = document.getElementById("log");
  if (!out) return;
  const esc = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  const inline = (s) =>
    esc(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+|[^)\s:]+)\)/g, '<a href="$2">$1</a>');
  const render = (md) => {
    md = md.replace(/<!--[\s\S]*?-->/g, "");
    const lines = md.split("\n");
    const html = [];
    let para = [];
    const stack = []; // open lists: their indents
    let item = null; // the open list item's text lines
    const flushPara = () => {
      if (para.length) html.push("<p>" + inline(para.join(" ")) + "</p>");
      para = [];
    };
    const flushItem = () => {
      if (item) html.push(inline(item.join(" ")));
      item = null;
    };
    const closeLists = (to) => {
      flushItem();
      while (stack.length > to) {
        html.push("</li></ul>");
        stack.pop();
      }
    };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.startsWith("```")) {
        flushPara();
        closeLists(0);
        const code = [];
        for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
        html.push("<pre><code>" + esc(code.join("\n")) + "</code></pre>");
        continue;
      }
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) {
        flushPara();
        closeLists(0);
        const n = h[1].length;
        const id = h[2].toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
        html.push(`<h${n} id="${id}">${inline(h[2])}</h${n}>`);
        continue;
      }
      const li = line.match(/^(\s*)[-*]\s+(.*)$/);
      if (li) {
        flushPara();
        const indent = li[1].length;
        if (!stack.length || indent > stack[stack.length - 1]) {
          flushItem();
          html.push("<ul><li>");
          stack.push(indent);
        } else {
          while (stack.length && indent < stack[stack.length - 1]) closeLists(stack.length - 1);
          flushItem();
          html.push("</li><li>");
        }
        item = [li[2]];
        continue;
      }
      if (!line.trim()) {
        flushPara();
        if (item && !(lines[i + 1] || "").match(/^\s+\S/)) closeLists(0);
        continue;
      }
      if (item && line.match(/^\s+\S/)) {
        item.push(line.trim());
        continue;
      }
      closeLists(0);
      para.push(line.trim());
    }
    flushPara();
    closeLists(0);
    return html.join("\n");
  };
  fetch(out.dataset.src, { cache: "no-cache" })
    .then((r) => (r.ok ? r.text() : Promise.reject(r.status)))
    .then((md) => {
      out.innerHTML = render(md);
      out.removeAttribute("aria-busy");
      if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
    })
    .catch(() => {
      out.innerHTML = out.dataset.fallback;
      out.removeAttribute("aria-busy");
    });
})();
