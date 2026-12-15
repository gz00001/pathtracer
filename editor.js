// A small code editor: a transparent textarea over a syntax-highlighted <pre>,
// with a line-number gutter and error markers.

const KW = 'fn|let|var|const|struct|return|if|else|for|loop|break|continue|while|switch|case|default|override|alias|true|false|discard|continuing|select|bitcast';
const TY = 'f32|u32|i32|f16|bool|vec[234][fiuh]?|mat[234]x[234][fh]?|array|ptr|atomic|sampler|uniform|storage|read_write|read|private|function|workgroup|texture_\\w+';
const RE = new RegExp(
  '(//.*$)|(/\\*[\\s\\S]*?\\*/)|(@\\w+)|(\\b0x[0-9a-fA-F]+[ui]?\\b|\\b\\d+\\.?\\d*(?:e[+-]?\\d+)?[fuih]?\\b|\\.\\d+(?:e[+-]?\\d+)?f?\\b)' +
  `|\\b(${KW})\\b|\\b(${TY})\\b|(\\b[A-Za-z_]\\w*(?=\\s*\\())`, 'gm');
const CLS = ['c', 'c', 'at', 'n', 'k', 't', 'f'];
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export function highlight(src) {
  let out = '', last = 0;
  src.replace(RE, (m, ...g) => {
    const off = g[g.length - 2];
    const i = g.findIndex((x, k) => k < 7 && x !== undefined);
    out += esc(src.slice(last, off)) + `<span class="${CLS[i]}">${esc(m)}</span>`;
    last = off + m.length;
    return m;
  });
  return out + esc(src.slice(last)) + '\n';
}

export function createEditor(root) {
  root.innerHTML = '<div class="gut"><pre></pre></div><div class="code"><pre class="hl" aria-hidden="true"></pre><textarea id="wgsl" spellcheck="false" autocapitalize="off" autocomplete="off" wrap="off" aria-label="WGSL source"></textarea></div>';
  const ta = root.querySelector('textarea'), hl = root.querySelector('.hl'), gut = root.querySelector('.gut pre');
  let errLines = new Set(), lines = 0, inputCb = () => {}, runCb = () => {};

  const paintGutter = () => {
    let s = '';
    for (let i = 1; i <= lines; i++) s += errLines.has(i) ? `<span class="e">${i}</span>\n` : i + '\n';
    gut.innerHTML = s;
  };
  const render = () => {
    hl.innerHTML = highlight(ta.value);
    const n = ta.value.split('\n').length;
    if (n !== lines) { lines = n; paintGutter(); }
    sync();
  };
  const sync = () => {
    hl.style.transform = `translate(${-ta.scrollLeft}px,${-ta.scrollTop}px)`;
    gut.style.transform = `translateY(${-ta.scrollTop}px)`;
  };
  ta.addEventListener('input', () => { render(); inputCb(); });
  ta.addEventListener('scroll', sync);
  ta.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); runCb(); return; }
    if (e.key === 'Tab' && !e.shiftKey) {
      e.preventDefault();
      if (!document.execCommand('insertText', false, '  ')) {
        const s = ta.selectionStart;
        ta.setRangeText('  ', s, ta.selectionEnd, 'end');
        render(); inputCb();
      }
    }
    if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey) {
      const s = ta.selectionStart, lineStart = ta.value.lastIndexOf('\n', s - 1) + 1;
      const indent = /^\s*/.exec(ta.value.slice(lineStart, s))[0] + (ta.value[s - 1] === '{' ? '  ' : '');
      if (indent) { e.preventDefault(); if (!document.execCommand('insertText', false, '\n' + indent)) { ta.setRangeText('\n' + indent, s, ta.selectionEnd, 'end'); render(); inputCb(); } }
    }
  });

  return {
    get value() { return ta.value; },
    set value(v) { ta.value = v; ta.scrollTop = 0; ta.scrollLeft = 0; render(); },
    onInput(cb) { inputCb = cb; },
    onRun(cb) { runCb = cb; },
    setErrors(list) { errLines = new Set(list); paintGutter(); },
    goto(line, col = 1) {
      const rows = ta.value.split('\n');
      let off = 0;
      for (let i = 0; i < line - 1 && i < rows.length; i++) off += rows[i].length + 1;
      ta.focus();
      ta.setSelectionRange(off + col - 1, off + (rows[line - 1] || '').length);
      const lh = parseFloat(getComputedStyle(ta).lineHeight) || 20;
      ta.scrollTop = Math.max(0, (line - 1) * lh - ta.clientHeight / 3);
      sync();
    },
  };
}
