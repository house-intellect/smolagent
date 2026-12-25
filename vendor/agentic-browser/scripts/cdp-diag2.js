// Track failed/blocked requests + dump modal pane HTML after click.
const puppeteer = require('puppeteer');

(async () => {
  const v = await (await fetch('http://127.0.0.1:9222/json/version')).json();
  const browser = await puppeteer.connect({ browserWSEndpoint: v.webSocketDebuggerUrl, defaultViewport: null });
  const pages = await browser.pages();
  const page = pages.find((p) => p.url().includes('store-listings'));
  if (!page) { console.log('no page'); process.exit(1); }

  const events = [];
  page.on('requestfailed', (req) => events.push({ ev: 'reqfail', url: req.url().slice(0, 160), err: req.failure() && req.failure().errorText }));
  page.on('response', (res) => { if (res.status() >= 400) events.push({ ev: 'http' + res.status(), url: res.url().slice(0, 160) }); });

  // click again (state may reset)
  const box = await page.evaluate(() => {
    const cb = document.querySelector('[debug-id=gemini-import-button]');
    const inner = cb.querySelector('button') || cb;
    const r = inner.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  });
  await page.mouse.click(box.x, box.y);
  console.log('clicked');

  await new Promise((r) => setTimeout(r, 6000));
  const dump = await page.evaluate(() => {
    const panes = [...document.querySelectorAll('.acx-overlay-container .pane')].map((p) => ({
      cls: p.className,
      html: p.innerHTML.slice(0, 600),
      children: p.children.length,
    }));
    return panes;
  });
  console.log('PANES', JSON.stringify(dump, null, 1));
  console.log('EVENTS', JSON.stringify(events.slice(0, 25), null, 1));
  await browser.disconnect();
})().catch((e) => { console.error('ERR', e.message); process.exit(1); });