// Step 1 of the Medium export (see build.py for step 2 and deployment).
// Renders the blog HTML in headless Chrome, screenshots every figure, table and display
// equation to PNG, swaps them for <img>, turns inline MathJax back into \(TeX\), drops the
// outline rail and interactive labs, and writes WORKDIR/raw_main.html + WORKDIR/site/img/.
//
//   npm install            # puppeteer-core only; uses the locally installed Google Chrome
//   node render.js ../../index.src.html out
const puppeteer = require('puppeteer-core');
const fs = require('fs');
const path = require('path');

const [INPUT, WORK = 'out'] = process.argv.slice(2);
if (!INPUT) { console.error('usage: node render.js <blog.html> [workdir]'); process.exit(2); }
const DIR = path.resolve(WORK);
const OUT = path.join(DIR, 'site');
const IMG = path.join(OUT, 'img');
const CHROME = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
fs.mkdirSync(IMG, { recursive: true });

(async () => {
  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: true,
    args: ['--allow-file-access-from-files'],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 820, height: 1200, deviceScaleFactor: 2 });
  await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: 'light' }]);
  await page.goto('file://' + path.resolve(INPUT), { waitUntil: 'networkidle0', timeout: 120000 });
  await page.evaluate(async () => {
    if (window.MathJax && MathJax.startup && MathJax.startup.promise) await MathJax.startup.promise;
    await document.fonts.ready;
  });
  await new Promise(r => setTimeout(r, 1500));

  // Strip nav + interactive labs, mark targets in document order.
  const targets = await page.evaluate(() => {
    document.querySelectorAll('nav.rail').forEach(n => n.remove());
    document.querySelectorAll('main .lab, main .ctl, main button, main input, main select, main label').forEach(n => n.remove());
    const shell = document.querySelector('.shell');
    if (shell) shell.style.display = 'block';
    const main = document.querySelector('main');
    main.style.maxWidth = '700px'; main.style.margin = '0 auto';
    const cand = [
      ...main.querySelectorAll('figure.fig'),
      ...main.querySelectorAll('.tbl'),
      ...[...main.querySelectorAll('table')].filter(t => !t.closest('.tbl')),
      ...main.querySelectorAll('.eq'),
      ...[...main.querySelectorAll('mjx-container[display="true"]')].filter(m => !m.closest('.eq')),
    ];
    const uniq = [...new Set(cand)].filter(el => !cand.some(o => o !== el && o.contains(el)));
    uniq.sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) ? -1 : 1);
    return uniq.map((el, i) => {
      el.setAttribute('data-mid', String(i + 1));
      const kind = el.matches('figure') ? 'fig' : (el.matches('.tbl,table') ? 'tbl' : 'eq');
      return { i: i + 1, kind };
    });
  });

  // Screenshot each target (figure without its caption: caption stays as text).
  for (const t of targets) {
    const el = await page.$(`[data-mid="${t.i}"]`);
    await page.evaluate(e => {
      const fc = e.matches('figure') ? e.querySelector('figcaption') : null;
      if (fc) fc.style.display = 'none';
      e.style.background = '#ffffff'; e.style.padding = e.matches('mjx-container') ? '6px 10px' : (e.style.padding || '');
    }, el);
    const name = `${String(t.i).padStart(2, '0')}_${t.kind}.png`;
    await el.screenshot({ path: path.join(IMG, name), captureBeyondViewport: true });
    await page.evaluate(e => { const fc = e.querySelector && e.querySelector('figcaption'); if (fc) fc.style.display = ''; }, el);
    t.file = name;
  }

  // Swap targets for <figure><img>, inline math back to TeX, dump.
  const html = await page.evaluate((targets) => {
    const texOf = new Map();
    for (const m of MathJax.startup.document.math) texOf.set(m.typesetRoot, m.math);
    const main = document.querySelector('main');
    for (const t of targets) {
      const el = main.querySelector(`[data-mid="${t.i}"]`);
      const fig = document.createElement('figure');
      const img = document.createElement('img');
      img.src = 'img/' + t.file;
      let alt = '';
      if (t.kind === 'eq') {
        const mj = el.matches('mjx-container') ? el : el.querySelector('mjx-container');
        alt = mj && texOf.get(mj) ? texOf.get(mj).trim() : 'equation';
      } else if (t.kind === 'fig') {
        const fc = el.querySelector('figcaption');
        alt = fc ? fc.textContent.trim().slice(0, 200) : 'figure';
        if (fc) { const cap = document.createElement('figcaption'); cap.innerHTML = fc.innerHTML; fig.appendChild(cap); }
      } else alt = 'table';
      img.alt = alt;
      fig.insertBefore(img, fig.firstChild);
      el.replaceWith(fig);
    }
    for (const mj of [...document.querySelectorAll('mjx-container')]) {
      const tex = texOf.get(mj);
      mj.replaceWith(document.createTextNode(tex != null ? `\\(${tex}\\)` : mj.textContent));
    }
    document.querySelectorAll('mjx-assistive-mml, script, style').forEach(n => n.remove());
    const header = document.querySelector('header.top');
    return main.innerHTML;
  }, targets);

  fs.writeFileSync(path.join(DIR, 'raw_main.html'), html);
  fs.writeFileSync(path.join(DIR, 'targets.json'), JSON.stringify(targets, null, 1));
  console.log('targets:', targets.length, targets.map(t => t.kind).join(','));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
