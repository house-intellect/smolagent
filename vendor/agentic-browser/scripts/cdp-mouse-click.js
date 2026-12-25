// Real CDP mouse click on Play Console "Import a file" + poll for modal file input.
const puppeteer = require('puppeteer');

(async () => {
  const v = await (await fetch('http://127.0.0.1:9222/json/version')).json();
  const browser = await puppeteer.connect({ browserWSEndpoint: v.webSocketDebuggerUrl, defaultViewport: null });
  const pages = await browser.pages();
  const page = pages.find((p) => p.url().includes('store-listings'));
  if (!page) {
    console.log(JSON.stringify({ error: 'no store-listings page', urls: pages.map((p) => p.url()) }));
    process.exit(1);
  }

  await page.evaluate(() => {
    const cb = document.querySelector('[debug-id=gemini-import-button]');
    if (cb) cb.scrollIntoView({ block: 'center' });
  });
  await new Promise((r) => setTimeout(r, 600));

  const box = await page.evaluate(() => {
    const cb = document.querySelector('[debug-id=gemini-import-button]');
    if (!cb) return { error: 'no console-button' };
    const inner = cb.querySelector('button') || cb;
    const r = inner.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2, w: r.width, h: r.height, tag: inner.tagName };
  });
  console.log('BOX', JSON.stringify(box));
  if (box.error) process.exit(1);

  await page.mouse.click(box.x, box.y);
  console.log('CLICKED at', JSON.stringify({ x: box.x, y: box.y }));

  for (let i = 0; i < 15; i++) {
    await new Promise((r) => setTimeout(r, 2000));
    const st = await page.evaluate(() => {
      const panes = document.querySelectorAll('.acx-overlay-container .pane');
      const res = [];
      for (const p of panes) {
        res.push({
          vis: p.className.includes('visible'),
          fileInputs: p.querySelectorAll('input[type=file]').length,
          txtLen: (p.innerText || '').length,
          txt: (p.innerText || '').slice(0, 100),
        });
      }
      return res;
    });
    console.log('poll' + i, JSON.stringify(st));
    if (st.some((p) => p.fileInputs > 0)) {
      console.log('FOUND FILE INPUT');
      break;
    }
  }
  await browser.disconnect();
})().catch((e) => {
  console.error('ERR', e.message);
  process.exit(1);
});