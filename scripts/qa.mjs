import { access, readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const expectedSections = ['home', 'what-is-dojo', 'architecture', 'try-v0', 'team', 'contact'];
const requiredFiles = ['index.html', 'styles.css', 'script.js', 'favicon.svg', '404.html', 'robots.txt', 'sitemap.xml', 'CITATION.cff', 'demo/example-report.html'];
const html = await readFile('index.html', 'utf8');
const css = await readFile('styles.css', 'utf8');
const script = await readFile('script.js', 'utf8');

const assert = (condition, message) => {
  if (!condition) {
    throw new Error(message);
  }
};

for (const file of requiredFiles) {
  await access(file);
}

const sectionIds = [...html.matchAll(/<section[^>]*\bid="([^"]+)"/g)].map((match) => match[1]);
const allIds = [...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
const internalLinks = [...html.matchAll(/href="#([^"]+)"/g)].map((match) => match[1]);
const duplicateIds = allIds.filter((id, index) => allIds.indexOf(id) !== index);

assert(sectionIds.join('|') === expectedSections.join('|'), 'Section order mismatch: ' + sectionIds.join(', '));
assert(duplicateIds.length === 0, 'Duplicate IDs found: ' + duplicateIds.join(', '));
for (const id of internalLinks) {
  assert(allIds.includes(id), 'Missing internal anchor target: #' + id);
}
assert(/<html\s+lang="en">/.test(html), 'Document language must be en');
assert(/<meta\s+name="viewport"\s+content="width=device-width, initial-scale=1">/.test(html), 'Viewport meta tag is missing');
assert(/<a\s+class="skip-link"\s+href="#main">/.test(html), 'Skip link is missing');
assert((html.match(/<details\b/g) ?? []).length === 10, 'Bibliography should include ten expandable references after the five featured papers');

for (const anchor of html.matchAll(/<a\b[^>]*target="_blank"[^>]*>/g)) {
  assert(/rel="[^"]*noopener[^"]*noreferrer[^"]*"/.test(anchor[0]), 'Unsafe new-tab link: ' + anchor[0]);
}

for (const token of [
  '--color-ivory: #f5f1eb',
  '--color-paper: #fffdf9',
  '--color-ink: #25221f',
  '--color-muted: #6e6861',
  '--color-terracotta: #8f3f30',
  '--color-sage: #2f634e',
  '--color-line: #d8d0c7',
  '--color-soft-gray: #e6e0d8',
  '--font-display: Georgia',
  '--font-body: Inter',
]) {
  assert(css.includes(token), 'Missing visual token: ' + token);
}

assert(css.includes('html.js-enabled [data-reveal]'), 'Reveal styles must be gated behind html.js-enabled');
assert(css.includes('html.js-enabled [data-reveal].is-visible'), 'Reveal styles must restore visible state with .is-visible');

for (const hook of [
  'function initMobileMenu',
  'function initScrollReveal',
  "classList.add('js-enabled')",
  'IntersectionObserver',
  "addEventListener('DOMContentLoaded'",
]) {
  assert(script.includes(hook), 'Missing progressive enhancement hook: ' + hook);
}

for (const contentMarker of [
  'Distributed Open Justice Oversight',
  'Data plane',
  'Model plane',
  'Clinical workflow',
  'Evidence object',
  'Selected publications from MIT Critical Data / DOJO',
  'Research that informs the DOJO evaluation layer.',
  'Distributed Open Justice Oversight (DOJO): A Community-Driven, Modality-Agnostic Platform for Adversarial Evaluation of Health AI',
  'https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818',
  'Agents Catching Agents: Shortcut Cascades and Benchmark Gaming in Clinical Multi-Agent Systems',
  'Silent Gaming and Observer Effects in the Evaluation of AI Agents',
  'ModaLens: Measuring Image Sensitivity in Report-Conditioned Medical VLMs',
  'Towards a Deterministic Math Solver for Clinical Language Models',
  'https://ssrn.com/abstract=7805464',
  'https://arxiv.org/abs/2608.03744',
  'https://arxiv.org/abs/2609.15635',
  'https://arxiv.org/abs/2609.10728',
  'Sources of bias in artificial intelligence that perpetuate healthcare disparities—A global review',
  'Clinical artificial intelligence quality improvement: towards continual monitoring and updating of AI algorithms in healthcare',
  'The myth of generalisability in clinical research and machine learning in health care',
  'Assessing the potential of GPT-4 to perpetuate racial and gender biases in health care: a model evaluation study',
  'Ethics of large language models in medicine and medical research',
  'Leveraging electronic health records for data science: common pitfalls and how to avoid them',
  'Equity in essence: a call for operationalising fairness in machine learning for healthcare',
  'The reproducibility crisis in the age of digital medicine',
  'The “inconvenient truth” about AI in healthcare',
  'An embedded ethics approach for AI development',
  'https://doi.org/10.1371/journal.pdig.0000022',
  'https://doi.org/10.1038/s41746-022-00611-y',
  'https://doi.org/10.1016/S2589-7500(20)30186-2',
  'https://doi.org/10.1016/S2589-7500(23)00225-X',
  'https://doi.org/10.1016/S2589-7500(23)00083-3',
  'https://doi.org/10.1016/S2589-7500(22)00154-6',
  'https://doi.org/10.1136/bmjhci-2020-100289',
  'https://doi.org/10.1038/s41746-019-0079-z',
  'https://doi.org/10.1038/s41746-019-0155-4',
  'https://doi.org/10.1038/s42256-020-0214-1',
  'Leo Celi',
  'mailto:lceli@mit.edu',
  'Sebastian Cajas',
  'mailto:sebasmos@mit.edu',
  'Yehudhah Rodriguez',
  'mailto:yehudhah.rodriguez@yachaytech.edu.ec',
]) {
  assert(html.includes(contentMarker), 'Missing compact-content marker: ' + contentMarker);
}

assert(!html.includes('Eight papers behind'), 'Bibliography title should not expose a paper count');

const mitCriticalDataMarks = html.match(/data-institutional-mark="mit-critical-data"/g) ?? [];
assert(mitCriticalDataMarks.length === 3, 'MIT Critical Data mark should appear in the header, What is DOJO, and footer');
assert((html.match(/assets\/mit-critical-data\.png/g) ?? []).length === 3, 'MIT Critical Data asset should be used in the three retained marks');
assert(html.includes('criticaldata.mit.edu'), 'Contact should retain the MIT Critical Data link');
const architectureSection = html.match(/<section[^>]*id="architecture"[\s\S]*?<\/section>/)?.[0] ?? '';
assert(!architectureSection.includes('data-institutional-mark="mit-critical-data"'), 'Architecture should not display the MIT Critical Data mark');

const tryV0Section = html.match(/<section[^>]*id="try-v0"[\s\S]*?<\/section>/)?.[0] ?? '';
for (const tryV0Marker of [
  'Try version 0',
  'pip install "git+https://github.com/criticaldata/dojo.git#subdirectory=audit"',
  'dojo audit --demo --out runs/demo',
  'dojo rerun runs/demo/record.json',
  'demo/example-report.html',
  'https://github.com/criticaldata/dojo/tree/main/audit',
  'synthetic data',
  'MLCommons',
  'ShortKit-ML',
  'https://github.com/criticaldata/ShortKit-ML',
  'https://www.medrxiv.org/content/10.64898/2026.04.29.26352053v1',
  'https://criticaldata.github.io/ShortKit-ML/',
]) {
  assert(tryV0Section.includes(tryV0Marker), 'Missing Try v0 marker: ' + tryV0Marker);
}
assert(!tryV0Section.includes('tree/v0/audit'), 'Try v0 section still contains a stale tree/v0 link');

const teamSection = html.replaceAll('&amp;', '&').match(/<section[^>]*id="team"[\s\S]*?<\/section>/)?.[0] ?? '';
for (const teamMarker of [
  'Research Team',
  'Principal Investigator',
  'Leo Celi',
  'Isaac Gavilanes',
  'Julie Chasseriaud',
  'Mohammad Shahin',
  'Sebastian Cajas',
  'Yehudhah Rodriguez',
  'assets/team/leo-celi.jpg',
  'assets/team/isaac-gavilanes.jpeg',
  'assets/team/julie-chasseriaud.jpeg',
  'assets/team/mohammad-shahin.jpg',
  'assets/team/sebastian-cajas.jpg',
  'assets/team/yehudhah-rodriguez.jpeg',
  'https://www.linkedin.com/in/leo-anthony-celi-b25131/',
  'https://scholar.google.com/citations?user=kssA7YwAAAAJ&hl=en',
  'https://scholar.google.com/citations?user=Ji1mE78AAAAJ&hl=es&authuser=1',
  'https://www.linkedin.com/in/julie-chasseriaud-007886227',
  'https://scholar.google.com/citations?hl=en&user=FoprsSQAAAAJ',
  'https://www.linkedin.com/in/mohammad-shahin-325493209',
  'https://www.linkedin.com/in/ACoAAFCatZYBoY-ysMaO68JsqcT9DlFLV0vs3gc',
  'https://scholar.google.com/citations?user=j1aZ9oYAAAAJ&hl=en',
  'https://www.linkedin.com/in/sebasmos777?originalSubdomain=ie',
  'https://scholar.google.com/citations?hl=en&user=lNl9qGAAAAAJ',
  'https://www.linkedin.com/in/yehudhah-kennedy-rodriguez-moran-27910b3b6',
]) {
  assert(teamSection.includes(teamMarker), 'Missing team marker: ' + teamMarker);
}
assert(!teamSection.includes('Individual profiles'), 'Team section still contains the unconfirmed-profile placeholder');

assert((html.match(/class="signal-orbit[^\"]*"/g) ?? []).length >= 3, 'Hero needs at least three orbital rings');
assert((css.match(/@keyframes signal-spin-/g) ?? []).length === 3, 'Hero needs three named orbital animations');
assert(/\.signal-core\s*\{[\s\S]*?background:\s*var\(--color-terracotta\)/.test(css), 'Hero core must use the Explore DOJO terracotta');
assert(css.includes('.signal-orbit::before'), 'Hero orbit needs satellite dots');
assert(css.includes('animation: signal-spin-outer'), 'Hero orbit needs animation');
assert(css.includes('.signal-orbit,'), 'Reduced motion must disable orbital animation');

const anatomyMarks = [...html.matchAll(/data-anatomy-mark="([^"]+)"/g)].map((match) => match[1]);
for (const mark of ['brain', 'thorax']) {
  assert(anatomyMarks.includes(mark), 'Missing native anatomy mark: ' + mark);
}
assert(anatomyMarks.length === 2, 'Compact page should use two restrained anatomy marks');
assert((html.match(/<svg\b/g) ?? []).length >= 2, 'Anatomy marks must use native SVG');
for (const [sectionId, mark] of Object.entries({
  'what-is-dojo': 'brain',
  architecture: 'thorax',
})) {
  const section = html.match(new RegExp('<section[^>]*id="' + sectionId + '"[\\s\\S]*?<\\/section>'))?.[0] ?? '';
  assert(section.includes('data-anatomy-mark="' + mark + '"'), 'Section ' + sectionId + ' needs anatomy mark ' + mark);
}
assert(html.includes('anatomy-detail'), 'Anatomy marks need internal detail lines');
assert(html.includes('anatomy-hatch'), 'Anatomy marks need engraved hatching');
assert(/\.anatomy-mark\s*\{[\s\S]*?position:\s*absolute/.test(css), 'Anatomy marks must be decorative positioned elements');
assert(css.includes('@keyframes anatomy-float'), 'Anatomy marks need a subtle float animation');

console.log('PASS compact structure, accessibility metadata, and anchor assertions');
console.log('PASS visual tokens, progressive enhancement, and content assertions');

let browser;
try {
  const chromeCandidates = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
  ];
  const detectedChrome = chromeCandidates.find((candidate) => existsSync(candidate));
  const executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || detectedChrome;
  browser = await chromium.launch({
    headless: true,
    ...(executablePath ? { executablePath } : {}),
  });
  const baseUrl = process.env.DOJO_QA_URL || 'http://127.0.0.1:4173/';
  const page = await browser.newPage({ viewport: { width: 320, height: 900 } });
  await page.goto(baseUrl, { waitUntil: 'domcontentloaded' });

  const pageState = await page.evaluate(() => ({
    lang: document.documentElement.lang,
    viewport: document.querySelector('meta[name="viewport"]')?.content,
    skipLink: document.querySelector('.skip-link')?.getAttribute('href'),
    sections: [...document.querySelectorAll('section')].map((section) => section.id),
    ids: [...document.querySelectorAll('[id]')].map((element) => element.id),
    internalLinks: [...document.querySelectorAll('a[href^="#"]')].map((link) => link.getAttribute('href').slice(1)),
    details: document.querySelectorAll('details').length,
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
    externalLinksSafe: [...document.querySelectorAll('a[target="_blank"]')].every((link) => {
      const rel = link.rel.split(/\s+/);
      return rel.includes('noopener') && rel.includes('noreferrer');
    }),
  }));

  assert(pageState.lang === 'en', 'Browser language assertion failed');
  assert(pageState.viewport === 'width=device-width, initial-scale=1', 'Browser viewport assertion failed');
  assert(pageState.skipLink === '#main', 'Browser skip-link assertion failed');
  assert(pageState.sections.join('|') === expectedSections.join('|'), 'Browser section order assertion failed');
  assert(new Set(pageState.ids).size === pageState.ids.length, 'Browser IDs are not unique');
  assert(pageState.internalLinks.every((id) => pageState.ids.includes(id)), 'Browser found a broken internal anchor');
  assert(pageState.details === 10, 'Browser bibliography reference count failed');
  assert(pageState.externalLinksSafe, 'Browser found an unsafe new-tab link');
  assert(pageState.scrollWidth <= pageState.clientWidth, 'Horizontal overflow at 320px: ' + pageState.scrollWidth + 'px');
  console.log('PASS browser structure and 320px overflow assertions');

  const toggle = page.locator('[data-mobile-menu-toggle]');
  const menu = page.locator('[data-mobile-menu]');
  await toggle.click();
  assert(await toggle.getAttribute('aria-expanded') === 'true', 'Mobile menu did not open');
  assert(await menu.isVisible(), 'Mobile menu is not visible after opening');
  await page.keyboard.press('Escape');
  assert(await toggle.getAttribute('aria-expanded') === 'false', 'Escape did not close mobile menu');
  assert(await page.evaluate(() => document.activeElement?.matches('[data-mobile-menu-toggle]')), 'Escape did not restore focus');
  console.log('PASS mobile-menu keyboard assertions');

  const firstPaper = page.locator('.paper-item').first();
  await firstPaper.locator('summary').click();
  assert(await firstPaper.getAttribute('open') !== null, 'Bibliography detail did not open');
  console.log('PASS bibliography interaction assertions');

  const reportUrl = new URL('demo/example-report.html', baseUrl).toString();
  const reportResponse = await page.goto(reportUrl, { waitUntil: 'domcontentloaded' });
  assert(reportResponse?.ok(), 'Example report did not load with HTTP 200');
  const reportText = await page.evaluate(() => document.body.innerText);
  assert(reportText.includes('SYNTHETIC DATA'), 'Example report is missing synthetic data badge');
  assert(reportText.includes('dojo rerun runs/demo/record.json'), 'Example report is missing rerun verification command');
  console.log('PASS example report browser assertions');
} finally {
  await browser?.close();
}
