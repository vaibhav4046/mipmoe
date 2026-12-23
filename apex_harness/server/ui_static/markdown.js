/* A small Markdown subset for model text: paragraphs, headings, lists, bold, inline code, fenced code.
   Parsed to plain objects, then built with DOM text nodes. Model text is never read as HTML. */
"use strict";

const FENCE = /^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*)[^`]*$/;
const HEADING = /^(#{1,6})\s+(.+?)\s*#*$/;
const LIST_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const COPIED_MS = 1600;

function readFence(lines, start) {
  const [, indent, mark, lang] = FENCE.exec(lines[start]);
  const body = [];
  let i = start + 1;
  for (; i < lines.length; i++) {
    const line = lines[i].trim();
    if (line.length >= mark.length && line === mark[0].repeat(line.length)) { i++; break; }
    body.push(lines[i].startsWith(indent) ? lines[i].slice(indent.length) : lines[i]);
  }
  return [{ type: "code", lang, text: body.join("\n") }, i];
}

function readList(lines, start) {
  const items = [];
  const indents = [];
  let i = start;
  for (; i < lines.length; i++) {
    const found = LIST_ITEM.exec(lines[i]);
    if (found) {
      const indent = found[1].length;
      while (indents.length && indent < indents[indents.length - 1]) indents.pop();
      if (!indents.length || indent > indents[indents.length - 1] + 1) indents.push(indent);
      const number = parseInt(found[2], 10);
      items.push({ depth: indents.length - 1, ordered: !Number.isNaN(number), number: number || 0, text: found[3] });
    } else if (lines[i].trim() === "") {
      if (!LIST_ITEM.test(lines[i + 1] || "")) break;
    } else if (/^\s/.test(lines[i]) && !FENCE.test(lines[i])) {
      items[items.length - 1].text += "\n" + lines[i].trim();
    } else break;
  }
  return [{ type: "list", items }, i];
}

function parseMarkdown(source) {
  const lines = String(source).replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  let text = [];
  const flush = () => {
    const joined = text.join("\n").trim();
    if (joined) blocks.push({ type: "text", text: joined });
    text = [];
  };
  for (let i = 0; i < lines.length;) {
    const heading = HEADING.exec(lines[i]);
    const reader = FENCE.test(lines[i]) ? readFence : LIST_ITEM.test(lines[i]) ? readList : null;
    if (reader) {
      flush();
      const [block, next] = reader(lines, i);
      blocks.push(block);
      i = next;
      continue;
    }
    if (heading || !lines[i].trim()) flush();
    if (heading) blocks.push({ type: "heading", level: heading[1].length, text: heading[2] });
    else text.push(lines[i]);
    i++;
  }
  flush();
  return blocks;
}

function parseInline(text) {
  const parts = [];
  const marks = /`([^`\n]+)`|\*\*(\S(?:[^\n]*?\S)?)\*\*/g;
  let from = 0;
  for (const found of text.matchAll(marks)) {
    if (found.index > from) parts.push(["text", text.slice(from, found.index)]);
    parts.push(found[1] !== undefined ? ["code", found[1]] : ["bold", parseInline(found[2])]);
    from = found.index + found[0].length;
  }
  if (from < text.length) parts.push(["text", text.slice(from)]);
  return parts;
}

function appendInline(node, parts) {
  for (const [kind, value] of parts) {
    if (kind === "text") node.append(document.createTextNode(value));
    else if (kind === "code") node.append(el("code", { text: value }));
    else node.append(appendInline(el("strong"), value));
  }
  return node;
}

function copyButton(text, label) {
  const button = el("button", { type: "button", class: "quiet" }, labelled("copy", label));
  button.addEventListener("click", async () => {
    let said = "Copied";
    try { await navigator.clipboard.writeText(text); } catch (_) { said = "Copy failed"; }
    button.replaceChildren(labelled(said === "Copied" ? "check" : "x", said));
    setTimeout(() => button.replaceChildren(labelled("copy", label)), COPIED_MS);
  });
  return button;
}

function commandLine(command) {
  return el("div", { class: "command" }, el("code", { text: command }), copyButton(command, "Copy"));
}

function renderList(items) {
  const root = el("div");
  const open = [];
  for (const item of items) {
    open.length = Math.min(open.length, item.depth + 1);
    if (!open[item.depth] || open[item.depth].ordered !== item.ordered) {
      const list = el(item.ordered ? "ol" : "ul", item.ordered && item.number !== 1 ? { start: item.number } : {});
      (item.depth ? open[item.depth - 1].entry : root).append(list);
      open[item.depth] = { list, ordered: item.ordered };
    }
    const level = open[item.depth];
    level.entry = appendInline(el("li"), parseInline(item.text));
    level.list.append(level.entry);
  }
  return root;
}

function renderBlock(block) {
  if (block.type === "code") {
    return el("div", { class: "codeblock" },
      el("header", {}, el("span", { text: block.lang || "code" }), copyButton(block.text, "Copy code")),
      el("pre", { tabindex: "0" }, el("code", { text: block.text })));
  }
  if (block.type === "list") return renderList(block.items);
  const tag = block.type === "heading" ? "h" + Math.min(block.level + 2, 6) : "p"; // the page owns h1 and h2
  return appendInline(el(tag), parseInline(block.text));
}

// Returns a painter: call it with the whole text so far. Blocks that did not change keep their nodes,
// so a selection or a focused copy button survives while the answer grows.
// ponytail: it parses the whole text on each call; parse only the tail if answers reach some 100 KB.
function proseView(node) {
  let seen = [];
  return (text) => {
    const blocks = parseMarkdown(text);
    const keys = blocks.map((block) => JSON.stringify(block));
    blocks.forEach((block, i) => {
      if (keys[i] === seen[i]) return;
      const fresh = renderBlock(block);
      if (node.children[i]) node.children[i].replaceWith(fresh);
      else node.append(fresh);
    });
    while (node.children.length > blocks.length) node.lastElementChild.remove();
    seen = keys;
  };
}
