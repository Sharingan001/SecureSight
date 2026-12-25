/** SecureSight web app. No build step: this file runs as it is. */

const API = '/api/v1';
const $ = id => document.getElementById(id);

/** Create an element. Text is always set as text, never as HTML, so filenames cannot inject code. */
function el(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
}

/* ── Who is signed in ─────────────────────────────────────── */
const Auth = {
    get token() { return localStorage.getItem('ss_token'); },
    get user() {
        try { return JSON.parse(localStorage.getItem('ss_user')) || {}; } catch { return {}; }
    },
    save(token, user) {
        if (token) localStorage.setItem('ss_token', token);
        if (user) localStorage.setItem('ss_user', JSON.stringify(user));
    },
    clear() {
        localStorage.removeItem('ss_token');
        localStorage.removeItem('ss_user');
    },
};
const canEdit = () => ['examiner', 'admin'].includes(Auth.user.role);
const seesEveryone = () => ['reviewer', 'admin'].includes(Auth.user.role);

/* ── Talking to the server ────────────────────────────────── */
async function request(url, opts = {}) {
    const res = await fetch(url, { ...opts, headers: { Accept: 'application/json', Authorization: `Bearer ${Auth.token}`, ...opts.headers } });
    if (res.status === 401) {
        Auth.clear();
        showSignIn('Your session has ended. Sign in again.');
        throw new Error('Your session has ended');
    }
    return res;
}

/** The server's message as text. Validation errors arrive as a list. */
function errorText(data, res) {
    if (Array.isArray(data.detail)) return data.detail.map(d => d.msg.replace('Value error, ', '')).join('. ');
    if (res.status === 429) return 'Too many requests. Wait a while and try again';
    return data.detail || data.error || `Server error ${res.status}`;
}

const json = body => ({ body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });

/** Call the API and return its JSON. Throws an Error with the server's message. */
async function api(path, method = 'GET', body) {
    const res = await request(API + path, { method, ...(body instanceof FormData ? { body } : body ? json(body) : {}) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(errorText(data, res));
    return data;
}

/* ── Messages ─────────────────────────────────────────────── */
function notify(text, isError = false) {
    const close = el('button', { className: 'btn quiet', textContent: 'Close', onclick: () => box.remove() });
    const box = el('div', { className: `notice${isError ? ' error' : ''}`, role: isError ? 'alert' : 'status' }, el('p', { textContent: text }), close);
    $('notices').append(box);
    if (isError) return;
    document.querySelectorAll('.notice.error').forEach(old => old.remove());  // it worked now
    setTimeout(() => box.remove(), 8000);
}

/** Run an action and show what went wrong, if anything did. */
async function attempt(what, action) {
    try {
        return await action();
    } catch (err) {
        if (Auth.token) notify(`${what}: ${err.message}`, true);
    }
}

function confirmFirst(title, text, yes) {
    $('confirmTitle').textContent = title;
    $('confirmText').textContent = text;
    $('confirmYes').textContent = yes;
    const box = $('confirm');
    box.returnValue = '';
    box.showModal();
    return new Promise(done => { box.onclose = () => done(box.returnValue === 'yes'); });
}

/* ── Dates and names ──────────────────────────────────────── */
/** The server sends UTC; SQLite leaves the zone out. */
function date(text) {
    const iso = text.replace(' ', 'T');
    return new Date(/(Z|[+-]\d\d:?\d\d)$/.test(iso) ? iso : `${iso}Z`);
}
const when = text => date(text).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
const whenExactly = text => date(text).toLocaleString([], { dateStyle: 'medium', timeStyle: 'long' });

/** LIKELY_FAKE -> Likely fake */
const words = code => code.charAt(0).toUpperCase() + code.slice(1).toLowerCase().replaceAll('_', ' ');

/* ── Pages: the address says what is open, so Back, refresh and links work ── */
let pageTimer;      // the next automatic refresh of the open page
let pageNumber = 0; // answers for a page that was left are ignored

const ROUTES = [
    [/^#\/analysis\/(\w+)$/, 'analysis', openAnalysis, 'list'],
    [/^#\/cases\/(\w+)$/, 'case', openCase, 'cases'],
    [/^#\/cases$/, 'cases', loadCases],
    [/^#\/users$/, 'users', loadUsers],
    [/^#\/account$/, 'account', loadAccount],
    [/^(#\/?)?$/, 'list', loadList],
];

async function route() {
    if (!Auth.token) return showSignIn();
    clearTimeout(pageTimer);
    const page = ++pageNumber;
    const [pattern, view, load, nav = view] = ROUTES.find(r => r[0].test(location.hash)) || ROUTES.at(-1);
    document.querySelectorAll('[data-nav]').forEach(a => (a.dataset.nav === nav ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
    try {
        await load(location.hash.match(pattern)?.[1], () => page === pageNumber);
        if (page === pageNumber) showView(view);
    } catch (err) {
        if (page !== pageNumber || !Auth.token) return;
        $('pageError').textContent = err.message;
        showView('error');
    }
}

function showView(name) {
    const view = $(`v-${name}`);
    if (!view.hidden) return;
    document.querySelectorAll('.page > section').forEach(v => { v.hidden = v !== view; });
    const title = view.querySelector('h1');
    document.title = `${title.textContent} · SecureSight`;
    window.scrollTo(0, 0);
    title.focus();
}

/** A table row whose link covers the whole row. */
function openRow(href, name, sub, ...cells) {
    return el('tr', { className: 'open' },
        el('td', { className: 'main' }, el('a', { href, title: name, textContent: name }), el('span', { className: 'sub', textContent: sub })), ...cells);
}
const cell = (text, className = '') => el('td', { className, textContent: text });
const emptyRow = text => el('tr', {}, el('td', { className: 'empty', colSpan: 9, textContent: text }));
const headRow = (...names) => el('tr', {}, ...names.map(([text, className = '']) => el('th', { textContent: text, className })));

/* ── Analyses ─────────────────────────────────────────────── */
const PAGE_SIZE = 20;
let listPage = 1;
let listRequest = 0;

function verdictMark(a) {
    if (a.status === 'failed') return el('span', { className: 'verdict v-failed', textContent: 'Could not be analysed' });
    if (!a.verdict) return el('span', { className: 'verdict waiting', textContent: 'Analysing…' });
    return el('span', { className: `verdict v-${a.verdict}`, textContent: words(a.verdict) });
}

const analysisHead = owner => headRow(['File'], ['Verdict'], ['Score', 'num'], ...(owner ? [['Uploaded by', 'opt']] : []), ['Added', 'opt']);
const analysisRow = owner => a => openRow(`#/analysis/${a.analysis_id}`, a.filename, `${a.evidence_id} · ${a.media_type}`,
    el('td', {}, verdictMark(a), ...(a.conclusion ? [el('span', { className: 'sub', textContent: `Signed: ${words(a.conclusion).toLowerCase()}` })] : [])),
    cell(a.overall_score == null ? '' : Math.round(a.overall_score), 'num'),
    ...(owner ? [cell(a.owner, 'opt')] : []),
    cell(when(a.created_at), 'when opt'));

async function loadList(_, stillOpen = () => true) {
    clearTimeout(pageTimer);
    const mine = ++listRequest;
    $('drop').hidden = !canEdit();
    $('listScope').hidden = !seesEveryone();
    const everyone = seesEveryone() && $('listScope').value === 'everyone';
    const query = new URLSearchParams({ page: listPage, per_page: PAGE_SIZE, everyone, q: $('listSearch').value.trim() });
    if ($('listVerdict').value) query.set('verdict', $('listVerdict').value);

    const { total, analyses } = await api(`/history?${query}`);
    if (mine !== listRequest || !stillOpen()) return;  // a newer search already answered

    const filtered = Boolean(query.get('q') || query.has('verdict'));
    $('listHead').replaceChildren(analysisHead(everyone));
    const rows = JSON.stringify([analyses, everyone, filtered]);
    if (rows !== $('listRows').shown) {  // an automatic refresh must not move the keyboard focus for nothing
        const focused = $('listRows').contains(document.activeElement) && document.activeElement.hash;
        $('listRows').shown = rows;
        $('listRows').replaceChildren(...(analyses.length ? analyses.map(analysisRow(everyone))
            : [emptyRow(filtered ? 'Nothing matches this search.' : canEdit() ? 'No analyses yet. Choose a photo or video above to start.' : 'No analyses yet.')]));
        if (focused) [...$('listRows').querySelectorAll('a')].find(a => a.hash === focused)?.focus();
    }
    const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    $('listPager').hidden = pages === 1;
    $('listInfo').textContent = `Page ${listPage} of ${pages}, ${total} in total`;
    $('listPrev').disabled = listPage <= 1;
    $('listNext').disabled = listPage >= pages;
    if (analyses.some(a => ['pending', 'processing'].includes(a.status))) pageTimer = setTimeout(() => refreshList().catch(() => {}), 5000);
}

const refreshList = () => ($('v-list').hidden ? Promise.resolve() : loadList());
const searchList = () => { listPage = 1; attempt('Could not load the analyses', refreshList); };
let searchTimer;
$('listSearch').addEventListener('input', () => { clearTimeout(searchTimer); searchTimer = setTimeout(searchList, 300); });
$('listVerdict').addEventListener('change', searchList);
$('listScope').addEventListener('change', searchList);
$('listPrev').addEventListener('click', () => { listPage--; attempt('Could not load the page', refreshList); });
$('listNext').addEventListener('click', () => { listPage++; attempt('Could not load the page', refreshList); });

/* ── Uploading ────────────────────────────────────────────── */
// Keep in step with ALLOWED_*_TYPES in config.py
const VALID_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/tiff',
                     'video/mp4', 'video/avi', 'video/mov', 'video/webm', 'video/mkv',
                     'video/quicktime', 'video/x-msvideo', 'video/x-matroska', 'video/matroska'];
const DROP_TEXT = $('dropText').textContent;
let uploading = false;

/** Send the files one after another. The server analyses them by itself, so the page may be closed after that. */
async function upload(fileList) {
    if (uploading) return;
    const files = [...fileList];
    const problems = [];
    let last;
    uploading = true;
    $('fileInput').disabled = true;
    $('drop').classList.add('busy');
    for (const [i, file] of files.entries()) {
        $('dropText').textContent = `Uploading ${files.length > 1 ? `${i + 1} of ${files.length}: ` : ''}${file.name}. Keep this page open.`;
        try {
            if (file.size > 500 * 1024 * 1024) throw new Error('larger than 500 MB');
            if (!VALID_TYPES.includes(file.type)) throw new Error('not a supported photo or video format');
            const body = new FormData();
            body.append('file', file);
            last = await api('/analyze', 'POST', body);
            refreshList().catch(() => {});
        } catch (err) {
            problems.push(`${file.name}: ${err.message}`);
            if (!Auth.token) break;
        }
    }
    uploading = false;
    $('fileInput').disabled = false;
    $('fileInput').value = '';  // so the same file can be chosen again
    $('drop').classList.remove('busy');
    $('dropText').textContent = DROP_TEXT;
    if (last?.cached) notify(`${files.length > 1 ? 'Some of these files were' : 'This file was'} uploaded before, so you see the earlier result.`);
    if (problems.length) notify(`Not uploaded\n${problems.join('\n')}`, true);
    if (files.length === 1 && last && !$('v-list').hidden) location.hash = `#/analysis/${last.analysis_id}`;
}

$('fileInput').addEventListener('change', e => { if (e.target.files.length) upload(e.target.files); });
$('drop').addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('over'); });
$('drop').addEventListener('dragleave', () => $('drop').classList.remove('over'));
$('drop').addEventListener('drop', e => {
    e.preventDefault();
    $('drop').classList.remove('over');
    if (e.dataTransfer.files.length) upload(e.dataTransfer.files);
});
window.addEventListener('beforeunload', e => { if (uploading) e.preventDefault(); });

/* ── One analysis ─────────────────────────────────────────── */
const DETECTORS = {
    ai_ensemble: 'Main AI detector', face_swap: 'Face-swap detector', xception: 'XceptionNet',
    audio: 'Voice', lipsync: 'Lip-sync', ela: 'Error level analysis', copy_move: 'Copied areas',
    jpeg_ghost: 'Mixed JPEG quality', exif: 'Metadata', eye_reflection: 'Eye reflections', shadow: 'Shadow and light',
    noise: 'Sensor noise', frequency: 'Fine detail', biometric: 'Face shape', temporal: 'Changes between frames',
};
const VIEWS = {
    original: ['Original', ''],
    flagged_face: ['Flagged face', 'The face that looked swapped the most.'],
    ela: ['Error levels', 'Bright areas reacted differently to being saved again. An edit can cause this, but so can sharp edges and text.'],
    copy_move: ['Copied areas', 'Areas that look copied from elsewhere in the picture. Repeating patterns can cause this too.'],
};
const MEANING = {
    AUTHENTIC: 'No sign of faking was found. That does not prove the file is real, because some fakes are missed.',
    LIKELY_AUTHENTIC: 'No strong sign of faking was found. That does not prove the file is real, because some fakes are missed.',
    SUSPICIOUS: 'Something looks off, but not enough to call it fake. A person should look at this one.',
    LIKELY_FAKE: 'There are strong signs of faking. Real files are sometimes flagged too, so check the evidence before you act on this.',
    CONFIRMED_FAKE: 'Several detectors found strong signs of faking. Check the evidence before you act on this.',
};
const STAGES = {
    queued: 'Waiting for a free worker', preprocessing: 'Reading the file and finding faces', pipelines: 'Running the detectors',
    visuals: 'Drawing the maps', report: 'Writing the report',
};
const ACTIONS = {
    evidence_intake: 'File received', analysis_start: 'Analysis started', analysis_complete: 'Analysis finished',
    analysis_failed: 'Analysis failed', analysis_deleted: 'Analysis deleted', duplicate_submission: 'Same file uploaded again',
    conclusion_signed: 'Conclusion signed',
};

let blobUrls = [];
let current;  // the analysis on screen

/** What decided the verdict, in words. The limits are those of ensemble.py. */
function reasons(data) {
    const score = name => data.pipeline_scores.find(p => p.pipeline === name)?.score;
    const failed = data.failed_pipelines;
    const pct = x => `${Math.round(x * 100)}%`;
    const face = score('face_swap');
    const main = score('ai_ensemble');
    const out = [];
    if (face >= 0.35) out.push(`A face looks swapped (${pct(face)}). This alone raised the score.`);
    else if (face != null) out.push(`No face looks swapped (${pct(face)}).`);
    else if (failed.includes('face_swap')) out.push('The face-swap check could not run, so a swapped face would not show here.');
    else out.push('No face was found, so a face swap could not be checked.');
    if (main != null) {
        const signs = main >= 0.5 ? 'strong signs' : main >= 0.04 ? 'weak signs' : 'no signs';
        out.push(`The main AI detector sees ${signs} of AI generation (${pct(main)}).`);
    }
    if (data.media_type === 'video') out.push('Videos that are entirely AI-made are often missed. For those, this check can lead to Suspicious at most.');
    const rest = failed.filter(p => p !== 'face_swap').map(p => DETECTORS[p] || p);
    if (rest.length) out.push(`Could not run on this file, so not counted: ${rest.join(', ')}.`);
    return out;
}

function showFinding(data) {
    const score = data.overall_score ?? 0;
    const edges = [0, ...data.verdict_limits, 100];
    const band = edges.findLastIndex((from, i) => i < edges.length - 1 && score >= from);
    const scale = el('div', { className: 'scale', role: 'img', ariaLabel: `Score ${Math.round(score)} on a scale from 0, real, to 100, fake` },
        ...edges.slice(1).map((to, i) => {
            const part = el('span', { className: i === band ? 'on' : '' });
            part.style.flex = `${to - edges[i]} 0 0`;
            return part;
        }));
    const marker = el('i');
    marker.style.left = `${score}%`;
    scale.append(marker);

    const checks = data.pipeline_scores.filter(p => !['ai_ensemble', 'face_swap'].includes(p.pipeline)).sort((a, b) => b.score - a.score);
    $('finding').className = `finding v-${data.verdict}`;
    $('finding').replaceChildren(
        el('p', { className: 'label', textContent: words(data.verdict) }),
        el('p', { className: 'score', textContent: `Score ${Math.round(score)} of 100` }),
        scale,
        el('div', { className: 'scale-ends' }, el('span', { textContent: 'Real' }), el('span', { textContent: 'Fake' })),
        el('h2', { textContent: 'What this means' }),
        el('p', { textContent: MEANING[data.verdict] }),
        el('h2', { textContent: 'Why' }),
        el('ul', {}, ...reasons(data).map(textContent => el('li', { textContent }))),
        ...(checks.length ? [el('details', {},
            el('summary', { textContent: `${checks.length} smaller checks` }),
            el('p', { className: 'hint', textContent: 'These hardly move the score. On their own, none of them tells real from fake reliably.' }),
            el('div', { className: 'checks' }, ...checks.flatMap(p => [
                el('span', { textContent: DETECTORS[p.pipeline] || p.pipeline }), el('meter', { value: p.score, ariaLabel: `${Math.round(p.score * 100)}%` }),
                el('b', { textContent: `${Math.round(p.score * 100)}%` })])))] : []));
}

async function openAnalysis(id, stillOpen) {
    const data = await api(`/results/${id}`);
    if (!stillOpen()) return;
    const isNew = current?.analysis_id !== id || current.status !== data.status;
    current = data;
    const done = data.status === 'completed';
    $('aName').textContent = data.filename;
    $('aMeta').textContent = `${data.evidence_id} · ${words(data.media_type)} · added ${when(data.created_at)}`;
    $('aHash').textContent = data.sha256;
    $('aReport').hidden = !data.report_url;
    $('aDelete').hidden = !canEdit();
    $('casePicker').hidden = !(canEdit() && done);
    if (isNew) {
        showTabs(data);
        showPicture('original');
        showExif(data);
    }
    loadCustody(id, stillOpen, data);
    if (data.status === 'failed') $('finding').replaceChildren();  // loadCustody fills in the cause
    $('conclusion').hidden = !done;
    if (done) {
        showFinding(data);
        showConclusion(data, !data.conclusion && canEdit());
        fillCasePicker(stillOpen);
    } else if (data.status !== 'failed') {
        $('finding').className = 'finding';
        const [label, bar] = [el('p', { className: 'score', textContent: 'Starting' }), el('progress', { max: 100, value: 3 })];
        $('finding').replaceChildren(el('p', { className: 'label', textContent: 'Analysing…' }), bar, label,
            el('p', { className: 'hint', textContent: 'You can leave this page. The analysis carries on, and the result will be under Analyses.' }));
        watchProgress(id, stillOpen, label, bar);
    }
}

/** What the examiner signed, or the form to do so. */
function showConclusion(data, editing) {
    $('signed').hidden = editing || !data.conclusion;
    $('unsigned').hidden = editing || Boolean(data.conclusion);
    $('signForm').hidden = !editing;
    $('signAgain').hidden = !canEdit();
    const form = $('signForm').elements;
    form.conclusion.value = data.conclusion || '';
    form.note.value = data.conclusion_note || '';
    if (!data.conclusion) return;
    $('signedLabel').textContent = words(data.conclusion);
    $('signedBy').textContent = `Signed by ${data.concluded_by}, ${whenExactly(data.concluded_at)}`;
    $('signedNote').textContent = data.conclusion_note;
}

$('signAgain').addEventListener('click', () => {
    showConclusion(current, true);
    $('signForm').elements.note.focus();
});

$('signForm').addEventListener('submit', async e => {
    e.preventDefault();
    const button = e.submitter;
    button.disabled = true;  // the report is written again, which takes a moment
    await attempt('Not signed', async () => {
        await api(`/results/${current.analysis_id}/conclusion`, 'PUT', Object.fromEntries(new FormData(e.target)));
        notify('Signed. The report now shows your conclusion.');
        await route();
    });
    button.disabled = false;
});

function watchProgress(id, stillOpen, label, bar) {
    pageTimer = setTimeout(async () => {
        // A short network problem: ask again
        const now = await api(`/results/${id}/progress`).catch(() => ({ stage: 'unknown' }));
        if (!stillOpen() || !Auth.token) return;
        if (['completed', 'failed'].includes(now.status)) return route();
        if (now.pct) bar.value = now.pct;
        label.textContent = STAGES[now.stage] || label.textContent;
        watchProgress(id, stillOpen, label, bar);
    }, 2000);
}

/** The tabs above the evidence: only the pictures that exist for this file. */
function showTabs(data) {
    const made = data.heatmap_urls.map(u => new URL(u, location.origin).searchParams.get('type'));
    const maps = Object.keys(VIEWS).filter(key => made.includes(key));
    $('viewTabs').replaceChildren(...['original', ...maps].map(key => el('button', { type: 'button', textContent: VIEWS[key][0], value: key, onclick: () => showPicture(key) })));
    $('viewTabs').hidden = !maps.length;
}

/** Show one picture of the evidence. Files need the sign-in token, so a plain <img src> cannot fetch them. */
async function showPicture(key) {
    const { analysis_id: id } = current;
    const shown = () => current.analysis_id === id && $('viewer').dataset.key === key;
    $('viewer').dataset.key = key;
    $('viewer').replaceChildren(el('p', { textContent: 'Loading…' }));
    $('viewHint').textContent = VIEWS[key][1];
    document.querySelectorAll('#viewTabs button').forEach(b => b.setAttribute('aria-pressed', b.value === key));
    try {
        const res = await request(`${API}/results/${id}/${key === 'original' ? 'original' : `heatmap?type=${key}`}`);
        if (!res.ok) throw new Error(errorText(await res.json().catch(() => ({})), res));
        const blob = await res.blob();
        if (!shown()) return;
        blobUrls.forEach(u => URL.revokeObjectURL(u));
        blobUrls = [URL.createObjectURL(blob)];
        const isVideo = blob.type.startsWith('video/');
        const media = el(isVideo ? 'video' : 'img', { src: blobUrls[0], onerror: () => $('viewer').replaceChildren(el('p', { textContent: 'Your browser cannot show this format. The analysis is not affected.' })) });
        if (isVideo) media.controls = true;
        else media.alt = key === 'original' ? current.filename : VIEWS[key][0];
        $('viewer').replaceChildren(media);
    } catch (err) {
        if (shown()) $('viewer').replaceChildren(el('p', { textContent: `Could not load the picture: ${err.message}` }));
    }
}

const EDITORS = ['photoshop', 'gimp', 'faceapp', 'faceswap', 'deepfacelab'];
const EXIF_FIRST = ['Image Make', 'Image Model', 'EXIF DateTimeOriginal', 'Image Software'];

function showExif(data) {
    const exif = data.exif_data || {};
    const keys = [...new Set([...EXIF_FIRST.filter(k => exif[k]), ...Object.keys(exif)])];
    const list = names => el('dl', { className: 'facts' }, ...names.flatMap(k => {
        const value = String(exif[k]);
        const edited = EDITORS.some(w => value.toLowerCase().includes(w));
        return [el('dt', { textContent: k }), el('dd', { textContent: value }, ...(edited ? [' ', el('span', { className: 'flag', textContent: '(editing software)' })] : []))];
    }));
    $('exif').replaceChildren(...(!keys.length
        ? [el('p', { className: 'muted', textContent: data.status === 'completed' ? 'None. Messengers and websites usually remove it, so this proves nothing by itself.' : 'Not read yet.' })]
        : [list(keys.slice(0, 10)), ...(keys.length > 10 ? [el('details', {}, el('summary', { textContent: `${keys.length - 10} more` }), list(keys.slice(10)))] : [])]));
}

async function loadCustody(id, stillOpen, data) {
    let items, failure = '';
    try {
        const log = await api(`/results/${id}/custody`);
        failure = log.findLast(l => l.action === 'analysis_failed')?.details || '';
        items = log.map(l => el('li', {}, el('time', { textContent: whenExactly(l.timestamp) }),
            el('div', {}, el('strong', { textContent: ACTIONS[l.action] || words(l.action) }), ` by ${l.actor}`, el('p', { className: 'hint', textContent: l.details }))));
    } catch (err) {
        items = [el('li', { textContent: `Could not load the log: ${err.message}` })];
    }
    if (!stillOpen()) return;
    $('custody').replaceChildren(...items);
    if (data.status !== 'failed') return;
    $('finding').className = 'finding v-failed';
    $('finding').replaceChildren(el('p', { className: 'label', textContent: 'Could not be analysed' }),
        el('p', { className: 'score', textContent: 'There is no verdict for this file. Upload it again to retry.' }), el('p', { className: 'hint', textContent: failure }));
}

async function fillCasePicker(stillOpen) {
    const picker = $('casePicker');
    const cases = (await api('/cases').catch(() => [])).filter(c => c.status !== 'closed');
    if (!stillOpen()) return;
    picker.replaceChildren(el('option', { value: '', textContent: cases.length ? 'Add to case…' : 'No open cases' }),
        ...cases.map(c => el('option', { value: c.case_id, textContent: c.name })));
    picker.disabled = !cases.length;
}

$('casePicker').addEventListener('change', async e => {
    const { value, selectedOptions: [{ textContent: name }] } = e.target;
    e.target.value = '';
    await attempt('Could not add it to the case', async () => {
        await api(`/cases/${value}/evidence`, 'POST', { analysis_id: current.analysis_id });
        notify(`Added to ${name}.`);
    });
});

$('aReport').addEventListener('click', () => attempt('Could not download the report', async () => {
    const res = await request(current.report_url);
    if (!res.ok) throw new Error(errorText(await res.json().catch(() => ({})), res));
    const link = el('a', { href: URL.createObjectURL(await res.blob()), download: `SecureSight_${current.evidence_id}.pdf` });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}));

$('copyHash').addEventListener('click', () => attempt('Could not copy', async () => {
    if (!navigator.clipboard) throw new Error('the browser allows this only over HTTPS. Select the text instead');
    await navigator.clipboard.writeText(current.sha256);
    notify('SHA-256 copied.');
}));

$('aDelete').addEventListener('click', async () => {
    const { analysis_id: id, filename } = current;
    if (!await confirmFirst(`Delete ${filename}?`, 'This removes the file, its result and its report. It cannot be undone. The chain of custody is kept.', 'Delete')) return;
    await attempt('Not deleted', async () => {
        await api(`/results/${id}`, 'DELETE');
        notify(`${filename} was deleted.`);
        location.hash = '#/';
    });
});

/* ── Cases ────────────────────────────────────────────────── */
const caseStatus = s => (s === 'review' ? 'In review' : words(s));

async function loadCases(_, stillOpen) {
    const cases = await api('/cases');
    if (!stillOpen()) return;
    const owner = seesEveryone();
    $('caseForm').hidden = !canEdit();
    $('caseHead').replaceChildren(headRow(['Case'], ['Status'], ['Evidence', 'num'], ...(owner ? [['Opened by', 'opt']] : []), ['Opened', 'opt']));
    $('caseRows').replaceChildren(...(cases.length ? cases.map(c => openRow(`#/cases/${c.case_id}`, c.name, c.reference || 'No reference',
        cell(caseStatus(c.status)), cell(c.evidence_count, 'num'), ...(owner ? [cell(c.owner, 'opt')] : []), cell(when(c.created_at), 'when opt')))
        : [emptyRow(canEdit() ? 'No cases yet. A case keeps the evidence and notes of one investigation together.' : 'No cases yet.')]));
}

$('caseForm').addEventListener('submit', e => {
    e.preventDefault();
    const { name, reference } = Object.fromEntries(new FormData(e.target));
    attempt('Could not create the case', async () => {
        const created = await api('/cases', 'POST', { name: name.trim(), reference: reference.trim() });
        e.target.reset();
        location.hash = `#/cases/${created.case_id}`;
    });
});

let openCaseId;

async function openCase(id, stillOpen) {
    const [c, evidence, notes] = await Promise.all([api(`/cases/${id}`), api(`/cases/${id}/evidence`), api(`/cases/${id}/notes`)]);
    if (!stillOpen()) return;
    openCaseId = id;
    const closed = c.status === 'closed';
    const deleted = c.evidence_count - evidence.length;
    $('caseName').textContent = c.name;
    $('caseMeta').textContent = [c.reference, `opened ${when(c.created_at)} by ${c.owner}`].filter(Boolean).join(' · ');
    $('caseStatus').value = c.status;
    $('caseStatus').disabled = !canEdit();
    $('caseClosed').hidden = !closed;
    $('noteForm').hidden = closed || !canEdit();
    $('evidenceHead').replaceChildren(analysisHead(false));
    $('evidenceRows').replaceChildren(
        ...(evidence.length ? evidence.map(analysisRow(false)) : [emptyRow('No evidence yet. Open an analysis and choose "Add to case".')]),
        ...(deleted > 0 ? [emptyRow(`${deleted} deleted ${deleted === 1 ? 'item is' : 'items are'} not shown.`)] : []));
    $('caseNotes').replaceChildren(...(notes.length ? notes.map(n => el('li', {}, el('time', { textContent: when(n.created_at) }),
        el('div', {}, el('p', { textContent: n.content }), el('span', { className: 'hint', textContent: n.author }))))
        : [el('li', { className: 'muted', textContent: 'No notes yet.' })]));
}

$('caseStatus').addEventListener('change', async e => {
    const status = e.target.value;
    const sure = status !== 'closed' || await confirmFirst('Close this case?', 'Its evidence and notes are locked until it is reopened. Who closed it, and when, is added to the notes.', 'Close case');
    if (sure) await attempt('Could not change the status', () => api(`/cases/${openCaseId}`, 'PUT', { status }));
    route();
});

$('noteForm').addEventListener('submit', e => {
    e.preventDefault();
    const input = e.target.elements.content;
    if (!input.value.trim()) return;
    attempt('Could not save the note', async () => {
        await api(`/cases/${openCaseId}/notes`, 'POST', { content: input.value.trim() });
        input.value = '';
        route();
    });
});

/* ── Users (admins) ───────────────────────────────────────── */
const ROLES = ['viewer', 'reviewer', 'examiner', 'admin'];
const roleOptions = selected => ROLES.map(r => el('option', { value: r, textContent: words(r), defaultSelected: r === selected }));
$('userForm').elements.role.append(...roleOptions('examiner'));

async function loadUsers(_, stillOpen = () => true) {
    const users = await api('/admin/users');
    if (stillOpen()) $('userRows').replaceChildren(...users.map(userRow));
}

function userRow(u) {
    const self = u.user_id === Auth.user.user_id;
    const path = `/admin/users/${u.user_id}`;
    const change = async (what, url, method, body) => {
        await attempt(what, async () => showTempPassword(await api(url, method, body)));
        attempt('Could not load the users', loadUsers);
    };
    const role = el('select', { className: 'field', ariaLabel: `Role of ${u.email}`, disabled: self,
        onchange: () => change('Could not change the role', path, 'PATCH', { role: role.value }) }, ...roleOptions(u.role));
    return el('tr', {},
        el('td', {}, el('div', { textContent: u.email }), ...(u.full_name ? [el('span', { className: 'sub', textContent: u.full_name })] : [])),
        el('td', {}, role), cell(u.has_2fa ? 'On' : 'Off'), cell(u.is_active ? 'Active' : 'Disabled'),
        el('td', {}, ...(self ? ['You'] : [el('div', { className: 'actions' },
            el('button', { className: 'btn', textContent: u.is_active ? 'Disable' : 'Enable',
                onclick: () => change('Could not change the status', path, 'PATCH', { is_active: !u.is_active }) }),
            el('button', { className: 'btn', textContent: 'Reset sign-in', onclick: async () => {
                if (await confirmFirst(`Reset the sign-in of ${u.email}?`, 'They get a new password. Their two-factor sign-in and API key are turned off, and they are signed out everywhere.', 'Reset sign-in')) {
                    change('Could not reset the sign-in', `${path}/reset`, 'POST');
                }
            } }))])));
}

function showTempPassword(user) {
    $('tempPassword').hidden = !user.temporary_password;
    $('tempPassword').replaceChildren(`Temporary password for ${user.email}: `, el('code', { textContent: user.temporary_password || '' }),
        '. It is shown only once. Ask them to change it under Account after signing in.');
}

$('userForm').addEventListener('submit', e => {
    e.preventDefault();
    attempt('Could not add the user', async () => {
        showTempPassword(await api('/admin/users', 'POST', Object.fromEntries(new FormData(e.target))));
        e.target.reset();
        await loadUsers();
    });
});

/* ── Account ──────────────────────────────────────────────── */
let twofaStep = 'start';  // start -> confirm, or disable when it is on

async function loadAccount(_, stillOpen) {
    const profile = await api('/auth/profile');
    if (!stillOpen()) return;
    $('accountWho').textContent = `${profile.email} · ${words(profile.role)}`;
    showTwofa(profile.has_2fa ? 'disable' : 'start');
}

function showTwofa(step) {
    twofaStep = step;
    const form = $('twofaForm');
    form.reset();
    form.elements.code.hidden = step === 'start';
    form.elements.code.required = step !== 'start';
    $('twofaSetup').hidden = step !== 'confirm';
    $('twofaButton').textContent = { start: 'Turn on', confirm: 'Confirm', disable: 'Turn off' }[step];
    $('twofaStatus').textContent = step === 'disable'
        ? 'On. Signing in needs your password and a code from your phone. If you lose the phone, an admin can reset it.'
        : 'Off. Turn it on so a stolen password is not enough to sign in.';
}

$('twofaForm').addEventListener('submit', e => {
    e.preventDefault();
    const body = { totp_code: e.target.elements.code.value };
    attempt('Two-factor sign-in was not changed', async () => {
        if (twofaStep === 'start') {
            const setup = await api('/auth/2fa/setup', 'POST');
            $('twofaQr').src = `data:image/svg+xml,${encodeURIComponent(setup.qr_svg)}`;
            $('twofaSecret').textContent = setup.secret;
            showTwofa('confirm');
        } else if (twofaStep === 'confirm') {
            await api('/auth/2fa/verify', 'POST', body);
            showTwofa('disable');
        } else {
            await api('/auth/2fa', 'DELETE', body);
            showTwofa('start');
        }
    });
});

$('passwordForm').addEventListener('submit', e => {
    e.preventDefault();
    const { current: now, next } = e.target.elements;
    attempt('Password not changed', async () => {
        Auth.save((await api('/auth/password', 'POST', { current_password: now.value, new_password: next.value })).access_token);
        e.target.reset();
        notify('Password changed.');
    });
});

/* ── Signing in and out ───────────────────────────────────── */
let registering = false;

function showSignIn(message = '') {
    clearTimeout(pageTimer);
    $('app').hidden = true;
    $('signin').hidden = false;
    $('authError').textContent = message;
    document.title = 'Sign in · SecureSight';
}

function askForCode(show) {
    const { totp_code: code } = $('authForm').elements;
    $('codeField').hidden = !show;
    code.required = show;
    code.value = '';
    if (show) code.focus();
}
$('authForm').elements.email.addEventListener('input', () => askForCode(false));  // another account may not use it

$('authSwitch').addEventListener('click', () => {
    registering = !registering;
    const title = registering ? 'Create an account' : 'Sign in';
    $('authTitle').textContent = $('authSubmit').textContent = title;
    $('authSwitch').textContent = registering ? 'I already have an account' : 'Create an account';
    $('nameField').hidden = $('passwordHint').hidden = !registering;
    $('authForm').elements.password.autocomplete = registering ? 'new-password' : 'current-password';
    $('authError').textContent = '';
    askForCode(false);
});

$('authForm').addEventListener('submit', async e => {
    e.preventDefault();
    const { email, password, full_name, totp_code } = Object.fromEntries(new FormData(e.target));
    const withCode = !$('codeField').hidden;
    const path = registering ? '/auth/register' : withCode ? '/auth/login/2fa' : '/auth/login';
    $('authError').textContent = '';
    $('authSubmit').disabled = true;
    try {
        const res = await fetch(API + path, { method: 'POST', ...json({ email: email.trim(), password, ...(registering && { full_name: full_name.trim() }), ...(withCode && { totp_code }) }) });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(errorText(data, res));
        if (data.requires_2fa) return askForCode(true);
        Auth.save(data.access_token, { email: data.email, role: data.role, user_id: data.user_id });
        location.reload();  // the page may still hold results of whoever was signed in before
    } catch (err) {
        $('authError').textContent = err.message;
    } finally {
        $('authSubmit').disabled = false;
    }
});

$('signOut').addEventListener('click', async () => {
    await fetch(`${API}/auth/logout`, { method: 'POST', headers: { Authorization: `Bearer ${Auth.token}` } }).catch(() => {});
    Auth.clear();
    location.hash = '';
    location.reload();  // leave nothing of this user in the page
});

/* ── Start ────────────────────────────────────────────────── */
function showUser() {
    $('accountLink').textContent = Auth.user.email || 'Account';
    $('usersNav').hidden = Auth.user.role !== 'admin';
}

async function start() {
    if (!Auth.token) return showSignIn();
    $('app').hidden = false;
    // An admin may have changed the role since the last visit
    await api('/auth/profile').then(p => Auth.save(null, p)).catch(() => {});
    if (!Auth.token) return;
    showUser();
    window.addEventListener('hashchange', route);
    route();
}
start();
