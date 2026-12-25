// Diagnose import button + click + broad modal detection + console/network.
const puppeteer = require('puppeteer');

(async () => {
  const v = await (await fetch('http://127.0.0.1:9222/json/version')).json();
  const browser = await puppeteer.connect({ browserWSEndpoint: v.webSocketDebuggerUrl, defaultViewport: null });
  const pages = await browser.pages();
  const page = pages.find((p) => p.url().includes('store-listings'));
  if (!page) { console.log(JSON.stringify({ error: 'no page', urls: pages.map((p) => p.url()) })); process.exit(1); }

  // capture console errors
  const logs = [];
  page.on('console', (m) => { if (['error', 'warning'].includes(m.type())) logs.push(m.type() + ': ' + m.text().slice(0, 200)); });
  page.on('pageerror', (e) => logs.push('pageerror: ' + String(e).slice(0, 200)));

  const info = await page.evaluate(() => {
    const cbs = [...document.querySelectorAll('[debug-id=gemini-import-button]')].map((cb) => {
      const inner = cb.querySelector('button') || cb;
      const r = inner.getBoundingClientRect();
      return {
        tag: inner.tagName, text: (inner.textContent || '').trim().slice(0, 40),
        x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height),
        visible: !!(inner.offsetParent || r.width > 0),
      };
    });
    const overlays = [...document.querySelectorAll('.acx-overlay-container')].map((o) => ({
      cls: o.className.slice(0, 80),
      panes: [...o.querySelectorAll('.pane')].map((p) => p.className.slice(0, 60)),
    }));
    const dialogs = document.querySelectorAll('[role=dialog], .modal, .acx-dialog').length;
    return { cbs, overlays, dialogs, url: location.href.slice(0, 120) };
  });
  console.log('PRE', JSON.stringify(info, null, 1));

  // pick the visible button
  const pick = info.cbs.find((c) => c.visible && c.w > 0) || info.cbs[0];
  if (!pick) { console.log('NO BUTTON'); process.exit(1); }
  const cx = pick.x + pick.w / 2, cy = pick.y + pick.h / 2;

  const at = await page.evaluate((x, y) => {
    const el = document.elementFromPoint(x, y);
    if (!el) return null;
    return { tag: el.tagName, debugId: el.getAttribute('debug-id'), cls: (el.className || '').toString().slice(0, 80) };
  }, cx, cy);
  console.log('AT POINT', JSON.stringify(at));

  await page.mouse.click(cx, cy);
  console.log('CLICKED', cx, cy);

  for (let i = 0; i < 8; i++) {
    await new Promise((r) => setTimeout(r, 1500));
    const st = await page.evaluate(() => {
      const panes = [...document.querySelectorAll('.acx-overlay-container .pane')].map((p) => ({
        vis: p.className.includes('visible'), fileInputs: p.querySelectorAll('input[type=file]').length,
        txt: (p.innerText || '').slice(0, 80),
      }));
      const dialogs = [...document.querySelectorAll('[role=dialog]')].map((d) => ({
        cls: (d.className || '').toString().slice(0, 60), fileInputs: d.querySelectorAll('input[type=file]').length,
        txt: (d.innerText || '').slice(0, 80),
      }));
      return { panes, dialogs, nOverlays: document.querySelectorAll('.acx-overlay-container').length };
    });
    console.log('poll' + i, JSON.stringify(st));
    if (st.panes.some((p) => p.fileInputs > 0) || st.dialogs.some((d) => d.fileInputs > 0)) { console.log('FOUND'); break; }
  }
  console.log('LOGS', JSON.stringify(logs.slice(0, 15)));
  await browser.disconnect();
})().catch((e) => { console.error('ERR', e.message); process.exit(1); });