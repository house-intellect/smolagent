// Find ANY file input on the page; if present, upload batch2 file directly.
const puppeteer = require('puppeteer');
const fs = require('fs');

(async () => {
  const v = await (await fetch('http://127.0.0.1:9222/json/version')).json();
  const browser = await puppeteer.connect({ browserWSEndpoint: v.webSocketDebuggerUrl, defaultViewport: null });
  const pages = await browser.pages();
  const page = pages.find((p) => p.url().includes('store-listings'));
  if (!page) { console.log('no page'); process.exit(1); }

  const scan = await page.evaluate(() => {
    const inputs = [...document.querySelectorAll('input[type=file]')].map((i) => ({
      id: i.id, name: i.name, accept: i.accept,
      inPane: !!i.closest('.acx-overlay-container .pane'),
      visible: !!(i.offsetParent || i.getBoundingClientRect().width > 0),
      parentCls: (i.parentElement && i.parentElement.className || '').toString().slice(0, 60),
    }));
    // also any element that looks like an upload dropzone
    const dropzones = [...document.querySelectorAll('[debug-id*=upload i], [debug-id*=import i], [debug-id*=file i]')].map((e) => ({
      tag: e.tagName, debugId: e.getAttribute('debug-id'), cls: (e.className || '').toString().slice(0, 60),
    }));
    return { inputs, dropzones };
  });
  console.log('SCAN', JSON.stringify(scan, null, 1));

  if (scan.inputs.length === 0) {
    // try opening modal via keyboard activation as fallback probe
    const info = await page.evaluate(() => {
      const cb = document.querySelector('[debug-id=gemini-import-button]');
      const inner = cb.querySelector('button') || cb;
      const cs = getComputedStyle(inner);
      return {
        disabled: inner.disabled, ariaDisabled: inner.getAttribute('aria-disabled'),
        pointerEvents: cs.pointerEvents, tabIndex: inner.tabIndex,
        outer: cb.outerHTML.slice(0, 300),
      };
    });
    console.log('BTN', JSON.stringify(info, null, 1));
  }
  await browser.disconnect();
})().catch((e) => { console.error('ERR', e.message); process.exit(1); });