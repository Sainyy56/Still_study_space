const $ = id => document.getElementById(id);
let uploading = false;
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}
async function request(url, options) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Unable to complete the request.');
  return data;
}
function studyUrl(topicId) {
  return '/study?topic=' + encodeURIComponent(topicId);
}
function renderChapters(topics) {
  const grid = $('chapterGrid');
  grid.replaceChildren();
  $('chapterCount').textContent = topics.length + (topics.length === 1 ? ' chapter' : ' chapters');
  if (!topics.length) {
    grid.append(node('p', 'No chapters yet. Upload your first PDF to get started.', 'empty-library'));
    return;
  }
  for (const chapter of topics) {
    const link = node('a', undefined, 'chapter-card');
    link.href = studyUrl(chapter.topicId);
    link.addEventListener('click', e => { if (uploading) e.preventDefault(); });
    const icon = node('span', '▤', 'chapter-icon');
    icon.setAttribute('aria-hidden', 'true');
    const copy = node('span', undefined, 'chapter-copy');
    copy.append(node('span', chapter.name, 'chapter-name'), node('span', chapter.pages + ' pages · ' + chapter.chunks + ' sections', 'chapter-meta'));
    const arrow = node('span', '↗', 'chapter-arrow');
    arrow.setAttribute('aria-hidden', 'true');
    link.append(icon, copy, arrow);
    grid.append(link);
  }
}
async function load() {
  try {
    renderChapters(await request('/topics'));
  } catch {
    $('chapterGrid').replaceChildren(node('p', 'Could not load your library. Check the local server and refresh.', 'empty-library'));
  }
  try {
    const health = await request('/health');
    $('healthText').textContent = health.ready ? 'Local AI ready' : 'Local AI offline';
    $('healthDot').classList.toggle('ready', health.ready);
    if (!health.ready) $('healthText').parentElement.title = 'Start Ollama and pull both models.';
  } catch {
    $('healthText').textContent = 'Local AI offline';
  }
}
function uploadStatus(message, error = false) {
  const status = $('uploadStatus');
  status.hidden = !message;
  status.textContent = message;
  status.classList.toggle('error', error);
}
async function upload(file) {
  if (!file || uploading) return;
  if (!file.name.toLowerCase().endsWith('.pdf')) { uploadStatus('Choose a PDF file to continue.', true); $('chapterFile').value = ''; return; }
  if (file.size > 20 * 1024 * 1024) { uploadStatus('Your PDF must be 20 MB or smaller.', true); $('chapterFile').value = ''; return; }
  uploading = true;
  $('chooseFile').disabled = true;
  $('chooseFile').textContent = 'Preparing your chapter…';
  uploadStatus('Reading ' + file.name + ' and building its study index. This may take a moment.');
  try {
    const data = new FormData();
    data.append('file', file);
    const topic = await request('/upload', { method: 'POST', body: data });
    uploadStatus('Chapter ready. Opening your study space…');
    window.location.assign(studyUrl(topic.topicId));
    return;
  } catch (error) {
    uploadStatus(error.message || 'Could not upload your chapter. Try again.', true);
    uploading = false;
    $('chooseFile').disabled = false;
    $('chooseFile').replaceChildren(node('span', '＋'), document.createTextNode(' Upload chapter'));
    $('chapterFile').value = '';
  }
}
$('chooseFile').onclick = () => $('chapterFile').click();
$('chapterFile').onchange = e => upload(e.target.files[0]);
const drop = $('dropZone');
drop.ondragover = e => { e.preventDefault(); if (!uploading) drop.classList.add('dragging'); };
drop.ondragleave = () => drop.classList.remove('dragging');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('dragging'); upload(e.dataTransfer.files[0]); };
load();
