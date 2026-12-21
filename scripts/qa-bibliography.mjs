import { readFile } from 'node:fs/promises';

const html = await readFile('index.html', 'utf8');
const researchLibrary = html.match(/<div class="research-library"[\s\S]*?<\/div>\s*<\/div>\s*<\/section>/)?.[0] ?? '';
const teamSection = html.match(/<section[^>]*id="team"[\s\S]*?<\/section>/)?.[0] ?? '';
const contactSection = html.match(/<section[^>]*id="contact"[\s\S]*?<\/section>/)?.[0] ?? '';

const assert = (condition, message) => {
  if (!condition) {
    throw new Error(message);
  }
};

const featuredCards = [...researchLibrary.matchAll(/<article class="paper-card paper-card--featured">([\s\S]*?)<\/article>/g)].map((match) => match[1]);
const featuredIndexes = featuredCards.map((card) => card.match(/class="paper-card__index">([^<]+)/)?.[1] ?? '');
const featuredTitles = featuredCards.map((card) => card.match(/<h4>([^<]+)<\/h4>/)?.[1] ?? '');

assert(featuredCards.length === 5, `Bibliography should contain five featured papers, found ${featuredCards.length}`);
assert(
  featuredIndexes.join('|') === '01 / DOJO article|02 / Multi-agent oversight|03 / Evaluation of AI agents|04 / Imaging audit|05 / Clinical calculation',
  `Featured bibliography numbering mismatch: ${featuredIndexes.join('|')}`,
);
assert(
  featuredTitles[0] === 'Distributed Open Justice Oversight (DOJO): A Community-Driven, Modality-Agnostic Platform for Adversarial Evaluation of Health AI',
  'The primary DOJO article is missing or out of order',
);
assert(
  featuredTitles[1] === 'Agents Catching Agents: Shortcut Cascades and Benchmark Gaming in Clinical Multi-Agent Systems',
  'Agents Catching Agents is missing or out of order',
);
assert(
  featuredTitles[2] === 'Silent Gaming and Observer Effects in the Evaluation of AI Agents',
  'Silent Gaming is missing or out of order',
);
assert(
  featuredTitles[3] === 'ModaLens: Measuring Image Sensitivity in Report-Conditioned Medical VLMs',
  'ModaLens is missing or out of order',
);
assert(
  featuredTitles[4] === 'Towards a Deterministic Math Solver for Clinical Language Models',
  'The deterministic math solver paper is missing or out of order',
);

for (const url of [
  'https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6676818',
  'https://papers.miccai.org/miccai-2026-sat/paper/MedAgent_040.pdf',
  'https://arxiv.org/abs/2608.03744',
  'https://github.com/criticaldata/benchmaxxing',
  'https://ssrn.com/abstract=7805464',
  'https://arxiv.org/abs/2609.15635',
  'https://github.com/criticaldata/MODALENS',
  'https://arxiv.org/abs/2609.10728',
  'https://github.com/felipeocampoos/BODHI-Medcalc-NeurIPS',
]) {
  assert(researchLibrary.includes(url), `Missing featured paper URL: ${url}`);
}

const paperList = html.match(/<div class="paper-list"[\s\S]*?<\/div>\s*<\/div>\s*<\/div>/)?.[0] ?? '';
const itemIndexes = [...paperList.matchAll(/class="paper-item__index">([^<]+)/g)].map((match) => match[1]);
const itemTitles = [...paperList.matchAll(/class="paper-item__title">([^<]+)/g)].map((match) => match[1]);

assert(itemIndexes.join('|') === '06|07|08|09|10|11|12|13|14|15', `Bibliography numbering mismatch: ${itemIndexes.join('|')}`);
assert(itemTitles[0] === 'Sources of bias in artificial intelligence that perpetuate healthcare disparities\u2014A global review', 'The bias review is missing or out of order');
assert(itemTitles[1] === 'Clinical artificial intelligence quality improvement: towards continual monitoring and updating of AI algorithms in healthcare', 'The clinical AI quality improvement paper is missing or out of order');
assert(itemTitles[2] === 'The myth of generalisability in clinical research and machine learning in health care', 'The generalisability paper is missing or out of order');
assert(itemTitles[3] === 'Assessing the potential of GPT-4 to perpetuate racial and gender biases in health care: a model evaluation study', 'The GPT-4 bias paper is missing or out of order');
assert(itemTitles[4] === 'Ethics of large language models in medicine and medical research', 'The LLM ethics paper is missing or out of order');
assert(itemTitles[5] === 'Leveraging electronic health records for data science: common pitfalls and how to avoid them', 'The EHR pitfalls paper is missing or out of order');
assert(itemTitles[6] === 'Equity in essence: a call for operationalising fairness in machine learning for healthcare', 'The equity paper is missing or out of order');
assert(itemTitles[7] === 'The reproducibility crisis in the age of digital medicine', 'The reproducibility paper is missing or out of order');
assert(itemTitles[8] === 'The \u201cinconvenient truth\u201d about AI in healthcare', 'The inconvenient truth paper is missing or out of order');
assert(itemTitles[9] === 'An embedded ethics approach for AI development', 'The embedded ethics paper is missing or out of order');

for (const url of [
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
]) {
  assert(paperList.includes(url), `Missing bibliography URL: ${url}`);
}

assert((html.match(/<details class="paper-item"/g) ?? []).length === 10, 'Bibliography should contain ten expandable references after the five featured papers');
assert(html.includes('Selected publications from MIT Critical Data / DOJO'), 'Selected publications label is missing');
for (const removedTitle of [
  'Machine learning in medicine',
  'Ethical machine learning in healthcare',
  'Dissecting racial bias in an algorithm used to manage the health of populations',
  'AI recognition of patient race in medical imaging',
  'Underdiagnosis bias of AI algorithms applied to chest radiographs',
  'Implementation frameworks for end-to-end clinical AI: the SALIENT framework',
  'Foundation models for generalist medical artificial intelligence',
]) {
  assert(!html.includes(removedTitle), `Unselected general reference remains: ${removedTitle}`);
}

assert(teamSection.includes('assets/team/isaac-gavilanes.jpeg'), 'Isaac Gavilanes photo is missing from the team section');
assert(teamSection.includes('<h3>Isaac Gavilanes</h3>'), 'Isaac Gavilanes profile is missing from the team section');
assert(teamSection.includes('https://scholar.google.com/citations?user=Ji1mE78AAAAJ&amp;hl=es&amp;authuser=1'), 'Isaac Gavilanes Google Scholar link is missing');
assert(teamSection.includes('https://www.linkedin.com/in/ACoAAFCatZYBoY-ysMaO68JsqcT9DlFLV0vs3gc'), 'Isaac Gavilanes LinkedIn link is missing');
assert(teamSection.includes('assets/team/mohammad-shahin.jpg'), 'Mohammad Shahin photo is missing from the team section');
assert(teamSection.includes('<h3>Mohammad Shahin</h3>'), 'Mohammad Shahin profile is missing from the team section');
assert(teamSection.includes('https://scholar.google.com/citations?hl=en&amp;user=FoprsSQAAAAJ'), 'Mohammad Shahin Google Scholar link is missing');
assert(teamSection.includes('https://www.linkedin.com/in/mohammad-shahin-325493209'), 'Mohammad Shahin LinkedIn link is missing');
assert(teamSection.indexOf('Isaac Gavilanes') < teamSection.indexOf('Julie Chasseriaud'), 'Multidisciplinary researchers are not alphabetized');
assert(teamSection.indexOf('Julie Chasseriaud') < teamSection.indexOf('Mohammad Shahin'), 'Mohammad Shahin is out of alphabetical order');
assert(teamSection.indexOf('Mohammad Shahin') < teamSection.indexOf('Sebastian Cajas'), 'Multidisciplinary researchers are not alphabetized');
assert(teamSection.indexOf('Sebastian Cajas') < teamSection.indexOf('Yehudhah Rodriguez'), 'Multidisciplinary researchers are not alphabetized');

assert(contactSection.includes('class="contact-people"'), 'Contact people list is missing');
for (const contactMarker of [
  'Leo Celi',
  'mailto:lceli@mit.edu',
  'lceli@mit.edu',
  'Sebastian Cajas',
  'mailto:sebasmos@mit.edu',
  'sebasmos@mit.edu',
  'Yehudhah Rodriguez',
  'mailto:yehudhah.rodriguez@yachaytech.edu.ec',
  'yehudhah.rodriguez@yachaytech.edu.ec',
]) {
  assert(contactSection.includes(contactMarker), `Missing contact marker: ${contactMarker}`);
}
console.log('PASS bibliography order, titles, URLs, and count assertions');
