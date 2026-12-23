const placesOf = (document, getComputedStyle) => {
  const out = [];
  const block = (n) => { let e = n.parentElement; while (getComputedStyle(e).display.startsWith('inline') && !getComputedStyle(e).display.includes('-')) e = e.parentElement; return e; };
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT), groups = new Map();
  while (walk.nextNode()) { const n = walk.currentNode; if (['SCRIPT', 'STYLE'].includes(n.parentElement.tagName)) continue; const b = block(n); if (!groups.has(b)) groups.set(b, []); groups.get(b).push(n); }
  for (const [b, nodes] of groups) {
    const all = []; for (const n of nodes) for (let i = 0; i < n.data.length; i++) all.push([n, i]);
    let i = 0, now = null;
    while (i < all.length) {
      while (i < all.length && /\s/.test(all[i][0].data[all[i][1]])) i++;
      if (i >= all.length) break;
      let j = i; while (j < all.length && !/\s/.test(all[j][0].data[all[j][1]])) j++;
      const spot = (k) => { const r = document.createRange(); r.setStart(all[k][0], all[k][1]); r.setEnd(all[k][0], all[k][1] + 1); return r.getBoundingClientRect(); };
      for (let k = i + 1; k < j; k++) { const a = spot(k - 1), b = spot(k); if (b.width && b.top > a.top + 0.6 * a.height && b.left < a.left) { j = k; break; } }      // broken at a hyphen
      let L = 1e9, T = 1e9, R = -1e9, B = -1e9, word = '';
      for (let k = i; k < j; ) {                                   // a word may run through several coloured parts, or be broken over lines
        const n = all[k][0]; let e = k; while (e < j && all[e][0] === n) e++;
        const r = document.createRange(); r.setStart(n, all[k][1]); r.setEnd(n, all[e - 1][1] + 1); const q = r.getBoundingClientRect();
        if (q.width) { L = Math.min(L, q.left); T = Math.min(T, q.top); R = Math.max(R, q.right); B = Math.max(B, q.bottom); }
        word += n.data.slice(all[k][1], all[e - 1][1] + 1); k = e;
      }
      if (R > L) {
        if (now && Math.abs((T + B) / 2 - (now.t + now.b) / 2) < 0.5 * Math.min(B - T, now.b - now.t) && L >= now.r - 2) { now.text += ' ' + word; now.r = R; now.t = Math.min(now.t, T); now.b = Math.max(now.b, B); }
        else { now = { text: word, l: L, t: T, r: R, b: B, type: b.dataset.t || b.closest('[data-t]')?.dataset.t || 'text' }; out.push(now); }
      }
      i = j;
    }
  }
  return out;
};
window.addEventListener('load', () => {
  const all = [...document.querySelectorAll('iframe')].map((f) => { const r = f.getBoundingClientRect(), d = f.contentDocument; return { x: r.left, y: r.top, w: r.width, h: r.height, tall: d.body.scrollHeight, pieces: placesOf(d, f.contentWindow.getComputedStyle.bind(f.contentWindow)) }; });
  const p = document.createElement('pre'); p.id = 'places'; p.style.display = 'none'; p.textContent = JSON.stringify({ scale: devicePixelRatio, pages: all }); document.body.append(p);
});
