/**
 * SecureSight — Dashboard Application
 * Professional forensic interface with auth, smooth animations.
 */

const API = window.location.origin + '/api/v1';

/* ═══ AUTH MANAGER ═════════════════════════════════════════ */
const Auth = {
    getToken() {
        return localStorage.getItem('ss_token');
    },
    setToken(token) {
        localStorage.setItem('ss_token', token);
    },
    clearToken() {
        localStorage.removeItem('ss_token');
        localStorage.removeItem('ss_user');
    },
    getUser() {
        try { return JSON.parse(localStorage.getItem('ss_user')); }
        catch { return null; }
    },
    setUser(user) {
        localStorage.setItem('ss_user', JSON.stringify(user));
    },
    isLoggedIn() {
        return !!this.getToken();
    },
    headers() {
        const h = { 'Accept': 'application/json' };
        const token = this.getToken();
        if (token) h['Authorization'] = `Bearer ${token}`;
        return h;
    },
    async logout() {
        if (this.getToken()) {
            try {
                await fetch(`${API}/auth/logout`, {
                    method: 'POST',
                    headers: this.headers()
                });
            } catch (e) {
                console.warn("Logout API failed, forcing local logout", e);
            }
        }
        this.clearToken();
        location.reload();  // leave nothing of this user in the page
    }
};

/** Authenticated fetch — adds Bearer token, handles 401 */
async function authFetch(url, opts = {}) {
    opts.headers = { ...Auth.headers(), ...(opts.headers || {}) };
    const res = await fetch(url, opts);
    if (res.status === 401) {
        Auth.clearToken();
        showAuthModal();
        throw new Error('Session expired — please log in again');
    }
    return res;
}

/** The server's message as text. Validation errors arrive as a list. */
function errorText(data, res) {
    if (Array.isArray(data.detail)) return data.detail.map(d => d.msg.replace('Value error, ', '')).join('. ');
    return data.detail || data.error || `Server error ${res.status}`;
}

/** Call the API and return its JSON. Throws an Error with the server's message. */
async function api(path, opts = {}) {
    if (opts.body && !(opts.body instanceof FormData)) {
        opts = { ...opts, body: JSON.stringify(opts.body), headers: { 'Content-Type': 'application/json' } };
    }
    const res = await authFetch(API + path, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(errorText(data, res));
    return data;
}

/** Create an element. Text is always set as text, never as HTML, so filenames cannot inject code. */
function el(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
}

/** Table row that opens something by mouse or keyboard. */
function linkRow(open, ...cells) {
    const tr = el('tr', { tabIndex: 0, onclick: open, onkeydown: e => { if (e.key === 'Enter') open(); } }, ...cells);
    tr.style.cursor = 'pointer';
    return tr;
}

/* ═══ AUTH UI ══════════════════════════════════════════════ */
function showAuthModal() {
    document.getElementById('authOverlay').classList.add('active');
    document.getElementById('authError').textContent = '';
}

function updateAuthUI() {
    const userInfo = document.getElementById('userInfo');
    const loginBtn = document.getElementById('loginBtn');

    if (Auth.isLoggedIn()) {
        const user = Auth.getUser();
        userInfo.textContent = user?.email?.split('@')[0] || 'User';
        userInfo.style.display = 'inline';
        document.getElementById('usersNav').hidden = user?.role !== 'admin';
        loginBtn.textContent = '↗ Logout';
        loginBtn.onclick = () => Auth.logout();
    } else {
        userInfo.style.display = 'none';
        loginBtn.textContent = '→ Login';
        loginBtn.onclick = () => showAuthModal();
    }
}

document.getElementById('userInfo').addEventListener('click', () => switchView('account'));

function askForCode(show) {
    document.getElementById('codeField').hidden = !show;
    document.getElementById('authCode').value = '';
    if (show) document.getElementById('authCode').focus();
}
document.getElementById('authEmail').addEventListener('input', () => askForCode(false));  // another account may not use 2FA

// Auth form tabs
document.querySelectorAll('.auth-tab').forEach(tab => {
    tab.addEventListener('click', () => {
        document.querySelectorAll('.auth-tab').forEach(t => t.classList.remove('active'));
        tab.classList.add('active');
        const isLogin = tab.dataset.mode === 'login';
        document.getElementById('authTitle').textContent = isLogin ? 'Welcome Back' : 'Create Account';
        document.getElementById('nameField').style.display = isLogin ? 'none' : 'block';
        document.getElementById('authSubmit').textContent = isLogin ? 'Sign In' : 'Create Account';
        document.getElementById('authForm').dataset.mode = tab.dataset.mode;
        askForCode(false);
        document.getElementById('authError').textContent = '';
    });
});

// Auth form submit
document.getElementById('authForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const form = e.target;
    const mode = form.dataset.mode || 'login';
    const email = document.getElementById('authEmail').value.trim();
    const password = document.getElementById('authPassword').value;
    const errEl = document.getElementById('authError');
    const submitBtn = document.getElementById('authSubmit');

    errEl.textContent = '';
    submitBtn.disabled = true;
    submitBtn.textContent = 'Please wait...';

    try {
        let endpoint = mode === 'login' ? '/auth/login' : '/auth/register';
        const body = { email, password };
        if (!document.getElementById('codeField').hidden) {
            endpoint = '/auth/login/2fa';
            body.totp_code = document.getElementById('authCode').value.trim();
        }
        if (mode === 'register') {
            body.full_name = document.getElementById('authName').value.trim();
        }

        const res = await fetch(`${API}${endpoint}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(errorText(data, res));
        }

        if (data.requires_2fa) {
            askForCode(true);
            return;
        }

        if (!data.access_token) {
            throw new Error('No access token received');
        }

        Auth.setToken(data.access_token);
        Auth.setUser({ email: data.email, role: data.role, user_id: data.user_id });

        location.reload();  // the page may still show results of whoever was signed in before

    } catch (err) {
        errEl.textContent = err.message;
    } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = mode === 'login' ? 'Sign In' : 'Create Account';
    }
});

/* ═══ NAVIGATION ═══════════════════════════════════════════ */
document.querySelectorAll('.nav-item').forEach(btn => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
});

function switchView(name) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));

    const view = document.getElementById(`v-${name}`);
    const btn = document.querySelector(`.nav-item[data-view="${name}"]`);
    if (view) view.classList.add('active');
    if (btn) btn.classList.add('active');
    if (name === 'cases') loadCases();
    if (name === 'users') loadUsers();
    if (name === 'account') loadAccount();
}

/* Header scroll effect */
window.addEventListener('scroll', () => {
    const header = document.getElementById('appHeader');
    header.classList.toggle('scrolled', window.scrollY > 20);
});

/* ═══ UPLOAD ═══════════════════════════════════════════════ */
const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const progressWrap = document.getElementById('progressWrap');
const progressFill = document.getElementById('progressFill');
const progressLabel = document.getElementById('progressLabel');
const progressPct = document.getElementById('progressPct');

uploadBox.addEventListener('click', () => {
    if (!Auth.isLoggedIn()) { showAuthModal(); return; }
    fileInput.click();
});
uploadBox.addEventListener('dragover', e => { e.preventDefault(); uploadBox.classList.add('dragover'); });
uploadBox.addEventListener('dragleave', () => uploadBox.classList.remove('dragover'));
uploadBox.addEventListener('drop', e => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    if (!Auth.isLoggedIn()) { showAuthModal(); return; }
    if (e.dataTransfer.files.length) processFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change', () => { if (fileInput.files.length) processFiles(fileInput.files); });

const VALID_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/tiff',
                     'video/mp4', 'video/avi', 'video/mov', 'video/webm', 'video/mkv',
                     'video/quicktime', 'video/x-msvideo', 'video/x-matroska', 'video/matroska'];

const STAGES = {  // stage from the server: [label, step to highlight]
    queued:        ['Waiting in queue...'],
    preprocessing: ['Extracting frames & detecting faces...', 'preprocess'],
    pipelines:     ['Running detectors...', 'detect'],
    visuals:       ['Generating heatmaps...', 'forensic'],
    report:        ['Building PDF report...', 'report'],
};

/** Analyse files one after another. One file opens its result; several open the history. */
async function processFiles(fileList) {
    if (!Auth.isLoggedIn()) { showAuthModal(); return; }
    const files = [...fileList];
    fileInput.value = '';  // so the same file can be chosen again
    uploadBox.style.display = 'none';
    progressWrap.classList.add('active');

    const problems = [];
    let result;
    for (const [i, file] of files.entries()) {
        const prefix = files.length > 1 ? `File ${i + 1} of ${files.length} (${file.name}): ` : '';
        try {
            result = await analyseFile(file, prefix);
        } catch (err) {
            problems.push(`${file.name}: ${err.message}`);
            if (!Auth.isLoggedIn()) break;
        }
    }

    progressWrap.classList.remove('active');
    uploadBox.style.display = '';
    historyPage = 1;
    loadHistory();
    if (files.length > 1) switchView('history');
    else if (result) { renderResults(result); switchView('results'); }
    if (problems.length) alert(`Not analysed:\n${problems.join('\n')}`);
}

async function analyseFile(file, prefix) {
    if (file.size > 500 * 1024 * 1024) throw new Error('larger than 500 MB');
    if (file.type && !VALID_TYPES.includes(file.type)) throw new Error(`unsupported file type ${file.type}`);

    document.querySelectorAll('.progress-step').forEach(s => s.classList.remove('active', 'done'));
    setProgress(3, `${prefix}Uploading...`);
    const body = new FormData();
    body.append('file', file);
    const submitted = await api('/analyze', { method: 'POST', body });
    if (submitted.status === 'completed') return submitted;  // same file analysed before

    const path = `/results/${submitted.analysis_id}`;
    const giveUp = Date.now() + 30 * 60 * 1000;
    while (Date.now() < giveUp) {
        await new Promise(r => setTimeout(r, 2000));
        let prog;
        try {
            prog = await api(`${path}/progress`);
        } catch (err) {
            if (!Auth.isLoggedIn()) throw err;
            continue;  // a short network problem: ask again
        }
        if (prog.status === 'failed') throw new Error('the analysis failed. Its chain of custody shows why');
        if (prog.status === 'completed') return api(path);
        const [label, step] = STAGES[prog.stage] || ['Analysing...'];
        setProgress(prog.pct, prefix + label);
        if (step) activateStep(step);
    }
    throw new Error('still running after 30 minutes. It will appear in History when it is done');
}

function setProgress(pct, label) {
    progressFill.style.width = `${pct}%`;
    progressPct.textContent = `${Math.round(pct)}%`;
    if (label) progressLabel.textContent = label;
}

function activateStep(name) {
    document.querySelectorAll('.progress-step').forEach(s => {
        if (s.dataset.step === name) s.classList.add('active');
        else if (s.classList.contains('active')) { s.classList.remove('active'); s.classList.add('done'); }
    });
}

/* ═══ RESULTS ══════════════════════════════════════════════ */
const DETECTORS = {
    face_swap: 'Face-Swap Detector', ai_video: 'AI-Video Detector', efficientnet: 'EfficientNet-B4', xception: 'XceptionNet',
    audio: 'Audio Deepfake', lipsync: 'Lip-Sync Verify',
    ela: 'Error Level Analysis', copy_move: 'Copy-Move Detection',
    jpeg_ghost: 'JPEG Ghost', exif: 'EXIF Metadata',
    eye_reflection: 'Eye Reflection', shadow: 'Shadow / Lighting',
    noise: 'Noise Pattern', frequency: 'Frequency Domain',
    biometric: 'Biometric Mesh', temporal: 'Temporal Consistency',
    ai_ensemble: 'Main AI Detector',
};

function renderResults(data) {
    if (!data) return;

    const score = data.overall_score ?? 0;
    const color = verdictColor(data.verdict);

    // Gauge
    const arc = document.getElementById('gaugeArc');
    const num = document.getElementById('gaugeNum');
    const circ = 2 * Math.PI * 90;
    arc.style.stroke = color;
    arc.style.color = color;
    setTimeout(() => { arc.style.strokeDashoffset = circ * (1 - score / 100); }, 80);
    animateNum(num, 0, score, 1800);

    // Verdict pill
    const pill = document.getElementById('verdictPill');
    pill.textContent = (data.verdict || '—').replace(/_/g, ' ');
    pill.className = `verdict-pill verdict-${data.verdict}`;

    const notes = [];
    if ((data.verdict || '').includes('AUTHENTIC')) notes.push('No sign of AI generation was found. This does not prove the file is real: some fakes are missed.');
    const skipped = (data.failed_pipelines || []).map(p => DETECTORS[p] || p);
    if (skipped.length) notes.push(`Could not run on this file, so not counted: ${skipped.join(', ')}.`);
    document.getElementById('resultNotes').replaceChildren(...notes.map(text => el('p', { textContent: text })));

    // Evidence info — use textContent to prevent XSS
    document.getElementById('eid').textContent = data.evidence_id || '—';
    document.getElementById('ehash').textContent = data.sha256 || '—';
    document.getElementById('efname').textContent = data.filename || '—';

    // Cached badge — shown when dedup hit (same file already analysed)
    const cachedBadge = document.getElementById('cachedBadge');
    if (cachedBadge) {
        cachedBadge.style.display = data.cached ? 'inline-flex' : 'none';
    }

    // Pipeline list
    const list = document.getElementById('pipelineList');
    list.innerHTML = '';

    const icons = {
        face_swap: '🎭', ai_video: '🎞️', efficientnet: '🧠', xception: '🔍', audio: '🎵', lipsync: '👄',
        ela: '📊', copy_move: '📋', jpeg_ghost: '👻', exif: '📷',
        eye_reflection: '👁️', shadow: '💡', noise: '📡',
        frequency: '📈', biometric: '🧬', temporal: '🎬', ai_ensemble: '🤖',
    };
    (data.pipeline_scores || []).forEach((p, i) => {
        const pct = (p.score * 100).toFixed(1);
        const barCol = scoreGradient(p.score);

        const el = document.createElement('div');
        el.className = 'pipe-item';

        // Build pipeline item with safe text (no innerHTML for user data)
        const iconEl = document.createElement('div');
        iconEl.className = `pipe-icon t${p.tier}`;
        iconEl.textContent = icons[p.pipeline] || '🔧';

        const infoEl = document.createElement('div');
        infoEl.className = 'pipe-info';
        const nameEl = document.createElement('div');
        nameEl.className = 'pipe-name';
        nameEl.textContent = DETECTORS[p.pipeline] || p.pipeline;
        const barTrack = document.createElement('div');
        barTrack.className = 'pipe-bar-track';
        const barFill = document.createElement('div');
        barFill.className = 'pipe-bar-fill';
        barFill.style.background = barCol;
        barTrack.appendChild(barFill);
        infoEl.appendChild(nameEl);
        infoEl.appendChild(barTrack);

        const scoreEl = document.createElement('span');
        scoreEl.className = 'pipe-score';
        scoreEl.style.color = barCol;
        scoreEl.textContent = `${pct}%`;

        const timeEl = document.createElement('span');
        timeEl.className = 'pipe-time';
        timeEl.textContent = `${p.execution_ms}ms`;

        el.appendChild(iconEl);
        el.appendChild(infoEl);
        el.appendChild(scoreEl);
        el.appendChild(timeEl);
        list.appendChild(el);

        setTimeout(() => {
            barFill.style.width = `${pct}%`;
        }, 150 + i * 60);
    });

    // Report / Custody buttons
    document.getElementById('btnReport').onclick = async () => {
        if (!data.report_url) return;
        try {
            // Must go through authFetch: a plain link cannot send the login token
            const res = await authFetch(`${window.location.origin}${data.report_url}`);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const link = document.createElement('a');
            link.href = URL.createObjectURL(await res.blob());
            link.download = `SecureSight_Report_${data.analysis_id}.pdf`;
            link.click();
            setTimeout(() => URL.revokeObjectURL(link.href), 60000);
        } catch (e) {
            alert(`Could not download the report: ${e.message}`);
        }
    };
    document.getElementById('btnCustody').onclick = () => {
        loadCustody(data.analysis_id);
        switchView('forensic');
    };

    document.getElementById('btnDelete').onclick = () => deleteAnalysis(data);
    showConclusion(data, !data.conclusion && canEdit());
    fillCasePicker(data);

    // Forensic viewer setup
    setupForensic(data);
}

/* ═══ EXAMINER'S CONCLUSION ════════════════════════════════ */
const canEdit = () => ['examiner', 'admin'].includes(Auth.getUser()?.role);

/** What the examiner signed, or the form to do so. */
function showConclusion(data, editing) {
    const $ = id => document.getElementById(id);
    $('conclusionCard').hidden = data.status !== 'completed';
    $('signed').hidden = editing || !data.conclusion;
    $('unsigned').hidden = editing || Boolean(data.conclusion);
    $('signForm').hidden = !editing;
    $('signAgain').hidden = !canEdit();
    $('signAgain').onclick = () => showConclusion(data, true);
    const fields = $('signForm').elements;
    fields.conclusion.value = data.conclusion || '';
    fields.note.value = data.conclusion_note || '';
    $('signForm').onsubmit = async e => {
        e.preventDefault();
        e.submitter.disabled = true;  // the report is written again, which takes a moment
        try {
            const signed = await api(`/results/${data.analysis_id}/conclusion`, { method: 'PUT', body: Object.fromEntries(new FormData(e.target)) });
            showConclusion(Object.assign(data, signed), false);
            loadCustody(data.analysis_id);
        } catch (err) {
            alert(`Not signed: ${err.message}`);
        }
        e.submitter.disabled = false;
    };
    if (!data.conclusion) return;
    $('signedLabel').textContent = data.conclusion.charAt(0) + data.conclusion.slice(1).toLowerCase();
    $('signedNote').textContent = data.conclusion_note;
    $('signedBy').textContent = `Signed by ${data.concluded_by}, ${new Date(data.concluded_at).toLocaleString()}`;
}

function animateNum(el, from, to, dur) {
    const start = performance.now();
    (function tick(now) {
        const p = Math.min((now - start) / dur, 1);
        const e = 1 - Math.pow(1 - p, 4);
        el.textContent = (from + (to - from) * e).toFixed(1);
        if (p < 1) requestAnimationFrame(tick);
    })(performance.now());
}

/* ═══ FORENSIC VIEWER ══════════════════════════════════════ */

// Track blob URLs so we can revoke them and avoid memory leaks
let _forensicBlobs = {};

function setupForensic(data) {
    // Normalise heatmap URL map: tab-key → relative API URL
    const heatmapMap = {};
    (data.heatmap_urls || []).forEach(u => {
        // flagged face tab
        if (u.includes('flagged_face')) heatmapMap['flagged_face'] = u;
        // ela tab
        if (u.includes('ela')) heatmapMap['ela'] = u;
        // copy_move tab
        if (u.includes('copy_move')) heatmapMap['copy_move'] = u;
    });

    // Revoke old blobs from previous analysis
    Object.values(_forensicBlobs).forEach(b => URL.revokeObjectURL(b));
    _forensicBlobs = {};

    const viewer = document.getElementById('viewer');

    // Helper — fetch image with auth and render as blob URL
    async function showAuthImage(apiRelUrl, altText) {
        viewer.innerHTML = '<div class="viewer-placeholder" style="animation:pulse 1s infinite">Loading…</div>';
        try {
            const fullUrl = `${window.location.origin}${apiRelUrl}`;
            const res = await authFetch(fullUrl);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const blob = await res.blob();
            const blobUrl = URL.createObjectURL(blob);
            _forensicBlobs[altText] = blobUrl;

            viewer.innerHTML = '';
            const isVideo = blob.type.startsWith('video/');
            const img = document.createElement(isVideo ? 'video' : 'img');
            if (isVideo) {
                img.controls = true;
                img.onerror = () => showPlaceholder('This browser cannot play this video format');
            }
            img.src = blobUrl;
            img.alt = altText;
            img.style.cssText = 'max-width:100%;max-height:500px;border-radius:8px;display:block;margin:auto';
            viewer.appendChild(img);
        } catch (e) {
            viewer.innerHTML = '';
            const p = document.createElement('div');
            p.className = 'viewer-placeholder';
            p.textContent = `Could not load ${altText}: ${e.message}`;
            viewer.appendChild(p);
        }
    }

    function showPlaceholder(text) {
        viewer.innerHTML = '';
        const p = document.createElement('div');
        p.className = 'viewer-placeholder';
        p.textContent = text;
        viewer.appendChild(p);
    }

    document.querySelectorAll('#fTabs .ftab').forEach(tab => {
        // Remove old listeners by cloning
        const fresh = tab.cloneNode(true);
        tab.parentNode.replaceChild(fresh, tab);
        fresh.addEventListener('click', () => {
            document.querySelectorAll('#fTabs .ftab').forEach(t => t.classList.remove('active'));
            fresh.classList.add('active');

            const key = fresh.dataset.tab;

            if (key === 'original') {
                if (data.analysis_id) {
                    showAuthImage(`/api/v1/results/${data.analysis_id}/original`, 'Original evidence file');
                } else {
                    showPlaceholder('No analysis loaded');
                }
            } else if (heatmapMap[key]) {
                showAuthImage(heatmapMap[key], key);
            } else {
                showPlaceholder(`${key.replace(/_/g, ' ')} — not generated for this file`);
            }
        });
    });

    // Auto-load original on analysis complete
    if (data.analysis_id) {
        showAuthImage(`/api/v1/results/${data.analysis_id}/original`, 'Original evidence file');
        // Mark original tab active
        document.querySelectorAll('#fTabs .ftab').forEach(t => {
            t.classList.toggle('active', t.dataset.tab === 'original');
        });
    } else {
        showPlaceholder('No analysis loaded');
    }

    // EXIF
    renderExif(data.exif_data);
}


function renderExif(exif) {
    const el = document.getElementById('exifList');
    if (!exif || Object.keys(exif).length === 0) {
        el.innerHTML = '';
        const msg = document.createElement('div');
        msg.style.cssText = 'grid-column:1/-1; text-align:center; color:var(--text-500); padding:1.5rem';
        msg.textContent = 'No EXIF metadata — data may have been stripped';
        el.appendChild(msg);
        return;
    }

    const warnings = ['photoshop', 'gimp', 'faceapp', 'faceswap', 'deepfacelab'];
    const priority = ['Image Make', 'Image Model', 'EXIF DateTimeOriginal', 'Image Software', 'EXIF ExifImageWidth', 'EXIF ExifImageLength'];
    const sorted = [...new Set([...priority.filter(k => exif[k]), ...Object.keys(exif)])];

    el.innerHTML = '';
    sorted.slice(0, 16).forEach(key => {
        const val = String(exif[key]);
        const isAlert = warnings.some(w => val.toLowerCase().includes(w));

        const entry = document.createElement('div');
        entry.className = `exif-entry${isAlert ? ' alert' : ''}`;

        const keyEl = document.createElement('div');
        keyEl.className = 'exif-key';
        keyEl.textContent = key;

        const valEl = document.createElement('div');
        valEl.className = 'exif-val';
        valEl.textContent = val;  // textContent — NOT innerHTML (XSS prevention)

        entry.appendChild(keyEl);
        entry.appendChild(valEl);
        el.appendChild(entry);
    });
}

async function loadCustody(id) {
    const tl = document.getElementById('custodyTl');
    try {
        const res = await authFetch(`${API}/results/${id}/custody`);
        if (!res.ok) throw new Error('Failed');
        const logs = await res.json();
        if (!logs.length) {
            tl.innerHTML = '';
            const msg = document.createElement('div');
            msg.style.cssText = 'color:var(--text-500);padding:1rem';
            msg.textContent = 'No entries';
            tl.appendChild(msg);
            return;
        }

        const actionLabels = {
            evidence_intake: '📥 Evidence Intake',
            analysis_start: '🔬 Analysis Started',
            analysis_complete: '✅ Analysis Completed',
            analysis_failed: '❌ Analysis Failed',
            analysis_deleted: '🗑️ Analysis Deleted',
            duplicate_submission: '♻️ Same File Uploaded Again',
            conclusion_signed: '✍️ Conclusion Signed',
        };

        tl.innerHTML = '';
        logs.forEach(l => {
            const item = document.createElement('div');
            item.className = 'tl-item';

            const timeEl = document.createElement('div');
            timeEl.className = 'tl-time';
            timeEl.textContent = l.timestamp;

            const actionEl = document.createElement('div');
            actionEl.className = 'tl-action';
            actionEl.textContent = actionLabels[l.action] || l.action;

            const detailEl = document.createElement('div');
            detailEl.className = 'tl-detail';
            detailEl.textContent = l.details;

            item.appendChild(timeEl);
            item.appendChild(actionEl);
            item.appendChild(detailEl);

            if (l.file_hash) {
                const hashEl = document.createElement('div');
                hashEl.className = 'tl-hash';
                hashEl.textContent = `SHA-256: ${l.file_hash.slice(0, 40)}…`;
                item.appendChild(hashEl);
            }

            tl.appendChild(item);
        });
    } catch {
        tl.innerHTML = '';
        const msg = document.createElement('div');
        msg.style.cssText = 'color:var(--text-500);padding:1rem';
        msg.textContent = 'Could not load custody log';
        tl.appendChild(msg);
    }
}

/* ═══ HISTORY ══════════════════════════════════════════════ */
const HISTORY_PAGE_SIZE = 20;
let historyPage = 1;
let historyRequest = 0;

function analysisRow(a) {
    const verdict = a.verdict
        ? el('span', { className: `verdict-pill verdict-${a.verdict}`, style: 'padding:4px 12px; font-size:0.7rem', textContent: a.verdict.replace(/_/g, ' ') })
        : '—';
    return linkRow(() => loadById(a.analysis_id),
        el('td', { className: 'mono text-accent', textContent: a.evidence_id }),
        el('td', { title: a.filename, textContent: a.filename.length > 28 ? a.filename.slice(0, 28) + '…' : a.filename }),
        el('td', { textContent: a.media_type }),
        el('td', {}, el('strong', { textContent: a.overall_score != null ? a.overall_score.toFixed(1) : '—' })),
        el('td', {}, verdict),
        el('td', { textContent: a.status }),
        el('td', { className: 'mono', style: 'color:var(--text-400)', textContent: new Date(a.created_at).toLocaleString() }));
}

function messageRow(text) {
    return el('tr', {}, el('td', { colSpan: 7, className: 'table-empty', textContent: text }));
}

async function loadHistory() {
    if (!Auth.isLoggedIn()) return;
    const request = ++historyRequest;
    const params = new URLSearchParams({ page: historyPage, per_page: HISTORY_PAGE_SIZE, q: document.getElementById('historySearch').value.trim() });
    const verdict = document.getElementById('historyVerdict').value;
    if (verdict) params.set('verdict', verdict);
    const scope = document.getElementById('historyScope');
    scope.hidden = !['reviewer', 'admin'].includes(Auth.getUser()?.role);
    const everyone = !scope.hidden && scope.value === 'everyone';
    params.set('everyone', everyone);

    let rows, total = 0;
    try {
        const data = await api(`/history?${params}`);
        total = data.total;
        rows = data.analyses.map(a => {
            const row = analysisRow(a);
            if (everyone) row.cells[1].append(el('div', { className: 'tl-time', textContent: a.owner }));
            return row;
        });
        if (!rows.length) rows = [messageRow(params.get('q') || verdict ? 'Nothing matches' : 'No analyses recorded')];
    } catch (err) {
        rows = [messageRow(`Could not load the history: ${err.message}`)];
    }
    if (request !== historyRequest) return;  // a newer search already answered

    document.getElementById('historyTbody').replaceChildren(...rows);
    const pages = Math.max(1, Math.ceil(total / HISTORY_PAGE_SIZE));
    document.getElementById('historyInfo').textContent = `Page ${historyPage} of ${pages} · ${total} total`;
    document.getElementById('historyPrev').disabled = historyPage <= 1;
    document.getElementById('historyNext').disabled = historyPage >= pages;
}

let searchTimer;
document.getElementById('historySearch').addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { historyPage = 1; loadHistory(); }, 300);
});
document.getElementById('historyVerdict').addEventListener('change', () => { historyPage = 1; loadHistory(); });
document.getElementById('historyScope').addEventListener('change', () => { historyPage = 1; loadHistory(); });
document.getElementById('historyPrev').addEventListener('click', () => { historyPage--; loadHistory(); });
document.getElementById('historyNext').addEventListener('click', () => { historyPage++; loadHistory(); });

async function loadById(id) {
    try {
        const data = await api(`/results/${id}`);
        if (data.status === 'completed') {
            renderResults(data);
            switchView('results');
        } else if (data.status === 'failed') {
            loadCustody(id);  // shows why
            switchView('forensic');
        } else {
            alert('This analysis is still running.');
        }
    } catch (err) {
        alert(`Could not open the analysis: ${err.message}`);
    }
}

async function deleteAnalysis(data) {
    if (!data.analysis_id) return;
    if (!confirm(`Delete "${data.filename}" and its report? This cannot be undone. The chain of custody log is kept.`)) return;
    try {
        await api(`/results/${data.analysis_id}`, { method: 'DELETE' });
        renderResults({});
        loadHistory();
        switchView('history');
    } catch (err) {
        alert(`Could not delete: ${err.message}`);
    }
}

/* ═══ CASES ════════════════════════════════════════════════ */
async function loadCases() {
    if (!Auth.isLoggedIn()) return;
    let rows;
    try {
        rows = (await api('/cases')).map(c => linkRow(() => openCase(c.case_id),
            el('td', {}, el('strong', { textContent: c.name })),
            el('td', { className: 'mono', textContent: c.reference || '—' }),
            el('td', { textContent: c.status.replace(/_/g, ' ') }),
            el('td', { textContent: c.evidence_count }),
            el('td', { className: 'mono', textContent: new Date(c.created_at).toLocaleDateString() })));
        if (!rows.length) rows = [messageRow('No cases yet. Create the first one above.')];
    } catch (err) {
        rows = [messageRow(`Could not load the cases: ${err.message}`)];
    }
    document.getElementById('caseTbody').replaceChildren(...rows);
}

document.getElementById('caseForm').addEventListener('submit', async e => {
    e.preventDefault();
    const form = e.target;
    try {
        const created = await api('/cases', { method: 'POST', body: { name: form.elements.name.value.trim(), reference: form.elements.reference.value.trim() } });
        form.reset();
        loadCases();
        openCase(created.case_id);
    } catch (err) {
        alert(`Could not create the case: ${err.message}`);
    }
});

let openCaseId = null;

async function openCase(id) {
    openCaseId = id;
    try {
        const [c, evidence, notes] = await Promise.all([api(`/cases/${id}`), api(`/cases/${id}/evidence`), api(`/cases/${id}/notes`)]);
        if (openCaseId !== id) return;
        const deleted = c.evidence_count - evidence.length;
        document.getElementById('caseTitle').textContent = c.name;
        document.getElementById('caseStatus').value = c.status;
        document.getElementById('caseEvidence').replaceChildren(
            ...(evidence.length ? evidence.map(analysisRow) : [messageRow('No evidence yet. Open a result and choose "Add to case".')]),
            ...(deleted > 0 ? [messageRow(`${deleted} deleted item(s) not shown`)] : []));
        document.getElementById('caseNotes').replaceChildren(...notes.map(n => el('div', { className: 'tl-item' },
            el('div', { className: 'tl-time', textContent: `${new Date(n.created_at).toLocaleString()} · ${n.author}` }),
            el('div', { className: 'tl-detail', style: 'white-space:pre-wrap', textContent: n.content }))));
        document.getElementById('caseDetail').hidden = false;
    } catch (err) {
        alert(`Could not open the case: ${err.message}`);
    }
}

document.getElementById('caseStatus').addEventListener('change', async e => {
    try {
        await api(`/cases/${openCaseId}`, { method: 'PUT', body: { status: e.target.value } });
        loadCases();
    } catch (err) {
        alert(`Could not change the status: ${err.message}`);
        openCase(openCaseId);
    }
});

document.getElementById('noteForm').addEventListener('submit', async e => {
    e.preventDefault();
    const input = e.target.elements.content;
    if (!input.value.trim()) return;
    try {
        await api(`/cases/${openCaseId}/notes`, { method: 'POST', body: { content: input.value.trim() } });
        input.value = '';
        openCase(openCaseId);
    } catch (err) {
        alert(`Could not save the note: ${err.message}`);
    }
});

/** The "Add to case" list on the results screen. */
async function fillCasePicker(data) {
    const picker = document.getElementById('casePicker');
    picker.replaceChildren(el('option', { value: '', textContent: '📁 Add to case…' }));
    picker.onchange = async () => {
        const name = picker.selectedOptions[0].textContent;
        try {
            await api(`/cases/${picker.value}/evidence`, { method: 'POST', body: { analysis_id: data.analysis_id } });
            picker.options[0].textContent = `✓ Added to ${name}`;
        } catch (err) {
            alert(`Could not add to the case: ${err.message}`);
        }
        picker.value = '';
    };
    if (!data.analysis_id) return;
    const cases = await api('/cases').catch(() => []);
    if (!cases.length) picker.options[0].textContent = '📁 Add to case (create one under Cases first)';
    picker.append(...cases.map(c => el('option', { value: c.case_id, textContent: c.name })));
}

/* ═══ USERS (admins) ═══════════════════════════════════════ */
const ROLES = ['viewer', 'reviewer', 'examiner', 'admin'];
const roleOptions = selected => ROLES.map(r => el('option', { value: r, textContent: r, defaultSelected: r === selected }));
document.getElementById('userForm').elements.role.append(...roleOptions('examiner'));

async function loadUsers() {
    let rows;
    try {
        rows = (await api('/admin/users')).map(userRow);
    } catch (err) {
        rows = [messageRow(`Could not load the users: ${err.message}`)];
    }
    document.getElementById('userTbody').replaceChildren(...rows);
}

function userRow(u) {
    const self = u.user_id === Auth.getUser()?.user_id;
    const path = `/admin/users/${u.user_id}`;
    const change = async (action, url, opts) => {
        try {
            showTempPassword(await api(url, opts));
        } catch (err) {
            alert(`Could not ${action}: ${err.message}`);
        }
        loadUsers();
    };
    const role = el('select', { className: 'field', ariaLabel: `Role of ${u.email}`, disabled: self,
        onchange: () => change('change the role', path, { method: 'PATCH', body: { role: role.value } }) }, ...roleOptions(u.role));
    return el('tr', {},
        el('td', { textContent: u.email }),
        el('td', { textContent: u.full_name || '—' }),
        el('td', {}, role),
        el('td', { textContent: u.has_2fa ? 'On' : 'Off' }),
        el('td', { textContent: u.is_active ? 'Active' : 'Disabled' }),
        el('td', {}, ...(self ? ['You'] : [
            el('button', { className: 'btn btn-ghost', textContent: u.is_active ? 'Disable' : 'Enable',
                onclick: () => change('change the status', path, { method: 'PATCH', body: { is_active: !u.is_active } }) }),
            ' ',
            el('button', { className: 'btn btn-ghost', textContent: 'Reset sign-in', onclick: () => {
                if (confirm(`Give ${u.email} a new password? This also turns off their two-factor sign-in and API key, and signs them out everywhere.`)) {
                    change('reset the sign-in', `${path}/reset`, { method: 'POST' });
                }
            } })])));
}

function showTempPassword(user) {
    const box = document.getElementById('tempPassword');
    box.hidden = !user.temporary_password;
    box.replaceChildren(`Temporary password for ${user.email}: `, el('code', { className: 'mono', textContent: user.temporary_password || '' }),
        '. It is shown only once. Ask them to change it after signing in, by clicking their name at the top.');
}

document.getElementById('userForm').addEventListener('submit', async e => {
    e.preventDefault();
    const form = e.target;
    try {
        showTempPassword(await api('/admin/users', { method: 'POST', body: Object.fromEntries(new FormData(form)) }));
        form.reset();
        loadUsers();
    } catch (err) {
        alert(`Could not add the user: ${err.message}`);
    }
});

/* ═══ ACCOUNT ══════════════════════════════════════════════ */
let twofaStep = 'start';  // start -> confirm, or disable when it is on

async function loadAccount() {
    const status = document.getElementById('twofaStatus');
    try {
        showTwofa((await api('/auth/profile')).has_2fa ? 'disable' : 'start');
    } catch (err) {
        status.textContent = `Could not load your account: ${err.message}`;
    }
}

function showTwofa(step) {
    twofaStep = step;
    const form = document.getElementById('twofaForm');
    form.reset();
    form.elements.code.hidden = step === 'start';
    form.elements.code.required = step !== 'start';
    document.getElementById('twofaSetup').hidden = step !== 'confirm';
    document.getElementById('twofaButton').textContent = { start: 'Turn on', confirm: 'Confirm', disable: 'Turn off' }[step];
    document.getElementById('twofaStatus').textContent = step === 'disable'
        ? 'On. Signing in needs your password and a code from your phone. If you lose the phone, an admin can reset it.'
        : 'Off. Turn it on so a stolen password is not enough to sign in.';
}

document.getElementById('twofaForm').addEventListener('submit', async e => {
    e.preventDefault();
    const body = { totp_code: e.target.elements.code.value };
    try {
        if (twofaStep === 'start') {
            const setup = await api('/auth/2fa/setup', { method: 'POST' });
            document.getElementById('twofaQr').src = `data:image/svg+xml,${encodeURIComponent(setup.qr_svg)}`;
            document.getElementById('twofaSecret').textContent = setup.secret;
            showTwofa('confirm');
        } else if (twofaStep === 'confirm') {
            await api('/auth/2fa/verify', { method: 'POST', body });
            showTwofa('disable');
        } else {
            await api('/auth/2fa', { method: 'DELETE', body });
            showTwofa('start');
        }
    } catch (err) {
        alert(err.message);
    }
});

document.getElementById('passwordForm').addEventListener('submit', async e => {
    e.preventDefault();
    const { current, next } = e.target.elements;
    try {
        const data = await api('/auth/password', { method: 'POST', body: { current_password: current.value, new_password: next.value } });
        Auth.setToken(data.access_token);
        e.target.reset();
        alert('Password changed.');
    } catch (err) {
        alert(`Password not changed: ${err.message}`);
    }
});

/* ═══ UTILITIES ════════════════════════════════════════════ */
function verdictColor(v) {
    return {
        AUTHENTIC: '#10b981', LIKELY_AUTHENTIC: '#84cc16', SUSPICIOUS: '#f59e0b',
        LIKELY_FAKE: '#f97316', CONFIRMED_FAKE: '#f43f5e'
    }[v] || '#64748b';
}

function scoreGradient(s) {
    if (s < 0.2) return '#10b981';
    if (s < 0.4) return '#84cc16';
    if (s < 0.6) return '#f59e0b';
    if (s < 0.8) return '#f97316';
    return '#f43f5e';
}

/* ═══ INIT ═════════════════════════════════════════════════ */
updateAuthUI();
if (Auth.isLoggedIn()) {
    loadHistory();
    api('/auth/profile').then(p => { Auth.setUser(p); updateAuthUI(); loadHistory(); }).catch(() => {});  // an admin may have changed the role
} else {
    showAuthModal();
}
