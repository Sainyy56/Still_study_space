const $ = id => document.getElementById(id);
let topic = null, busy = false, topics = [], generation = 0, previousQuestion = null;
const welcome = $('welcome').cloneNode(true);
const initialTopic = new URLSearchParams(window.location.search).get('topic');
function element(tag,text,cls){ const e=document.createElement(tag); if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e; }
// Render a limited Markdown subset without injecting model output as HTML.
function inlineMarkdown(parent,text){
  const pattern=/(\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|`[^`\n]+`)/g;
  let last=0;
  for(const match of text.matchAll(pattern)){
    parent.append(document.createTextNode(text.slice(last,match.index)));
    const token=match[0];
    const strong=token.startsWith('**')||token.startsWith('__');
    const tag=strong?'strong':token.startsWith('`')?'code':'em';
    const n=strong?2:1;
    parent.append(element(tag,token.slice(n,-n)));
    last=match.index+token.length;
  }
  parent.append(document.createTextNode(text.slice(last)));
}
function renderMarkdown(container,text){
  container.classList.add('answer-body');
  container.replaceChildren();
  let list=null;
  for(const line of text.split(/\r?\n/)){
    if(!line.trim()){list=null;container.append(element('div',undefined,'answer-gap'));continue;}
    const heading=line.match(/^#{1,6}\s+(.+)$/);
    const bullet=line.match(/^\s*[-*+]\s+(.+)$/);
    const numbered=line.match(/^\s*\d+[.)]\s+(.+)$/);
    if(bullet||numbered){
      const tag=bullet?'ul':'ol';
      if(!list||list.tagName!==tag.toUpperCase()){list=element(tag);container.append(list);}
      const item=element('li');inlineMarkdown(item,(bullet||numbered)[1]);list.append(item);
    }else{
      list=null;
      const block=element(heading?'h4':'div');inlineMarkdown(block,heading?heading[1]:line);container.append(block);
    }
  }
}
async function api(url,opts){const r=await fetch(url,opts);const d=await r.json();if(!r.ok)throw Error(typeof d.detail==='string'?d.detail:'Request failed. Check your input.');return d}
function status(s){$('notice').textContent=s}
function controls(){ $('question').disabled=!topic||busy;$('send').disabled=!topic||busy||!$('question').value.trim();$('uploadBtn').disabled=busy;$('clearBtn').disabled=busy;}
function attachWelcome(){const node=welcome.cloneNode(true);$('conversation').replaceChildren(node);node.querySelector('#browseBtn').onclick=()=> $('file').click();node.querySelector('#suggestions').hidden=!topic||!/sound/i.test(topic.name);node.querySelectorAll('.suggestions button').forEach(b=>b.onclick=()=>{ $('question').value=b.textContent;send(); });const drop=node.querySelector('#drop');drop.ondragover=e=>{e.preventDefault();drop.classList.add('drag')};drop.ondragleave=()=>drop.classList.remove('drag');drop.ondrop=e=>{e.preventDefault();drop.classList.remove('drag');upload(e.dataTransfer.files[0])};if(topic){drop.hidden=true;const label=node.querySelector('.eyebrow');label.textContent=topic.name.replace(/\.pdf$/i,'');}else{node.querySelector('.eyebrow').textContent='START A CHAPTER';node.querySelector('h2').textContent='Choose a chapter to begin.';node.querySelector('.intro').textContent='Upload a PDF or choose a chapter from your library.';}}
function renderLibrary(){const lib=$('library');lib.replaceChildren();if(!topics.length){lib.append(element('p','No chapters yet.','quiet'));return}topics.forEach(t=>{const b=element('button');if(topic?.topicId===t.topicId)b.className='active';b.disabled=busy;const icon=element('span','▤','file-icon'),copy=element('span');copy.append(element('b',t.name),element('small',t.pages+' pages · '+t.chunks+' sections'));b.append(icon,copy);b.onclick=()=>select(t);lib.append(b)})}
function resetInsight(){ $('diagram').className='empty-diagram';$('diagram').replaceChildren(element('span','◇'),element('p','Diagrams appear here when they match an answer.'));$('sources').replaceChildren(element('p','Ask a question to see which pages support your answer.','quiet'));}
function select(t){if(busy)return;topic=t;generation++;previousQuestion=null;const url=new URL(window.location.href);url.searchParams.set('topic',t.topicId);history.replaceState(null,'',url);$('chapterTitle').textContent=t.name.replace(/\.pdf$/i,'');$('activeName').textContent=t.name;$('activeMeta').textContent='Indexed and ready to study'+(t.diagramCount?' · '+t.diagramCount+' extracted diagrams':'')+(t.ocrPages?.length?' · '+t.ocrPages.length+' OCR pages':'');$('pages').textContent=t.pages;$('chunks').textContent=t.chunks;resetInsight();renderLibrary();attachWelcome();status('');controls()}
async function load(){try{topics=await api('/topics');renderLibrary();if(topics.length)select(topics.find(t=>t.topicId===initialTopic)||topics[0]);}catch(e){status('Cannot connect to the local server.')}try{const h=await api('/health');$('modelStatus').textContent=h.ready?'Local AI ready':'Local AI offline';$('modelDetail').textContent=h.ready?h.model:'Start Ollama and pull models';$('dot').classList.toggle('ready',h.ready)}catch{}}
async function upload(file){if(!file||busy)return;busy=true;controls();renderLibrary();status('Reading chapter, extracting diagrams and generating embeddings… (OCR if needed)');try{const fd=new FormData();fd.append('file',file);const t=await api('/upload',{method:'POST',body:fd});topics.unshift(t);busy=false;select(t);status('Indexed successfully · '+(t.diagramCount||0)+' extracted diagrams'+(t.ocrPages?.length?' · OCR on '+t.ocrPages.length+' pages':''))}catch(e){status(e.message)}finally{busy=false;controls();renderLibrary();$('file').value=''}}
function add(text,type){const w=$('conversation');w.querySelector('#welcome')?.remove();const m=element('article',undefined,'message '+type);if(type==='assistant')m.append(element('span','✳  STILL TUTOR','tag'));m.append(element('div',text));w.append(m);w.scrollTop=w.scrollHeight;return m}
function showEvidence(r,m){resetInsight();if(r.image){const im=document.createElement('img');im.src=r.image.url;im.alt=r.image.title;im.className='diagram-img';$('diagram').className='';$('diagram').replaceChildren(im,element('p',r.image.title,'quiet'));im.id='latestDiagram';const inline=im.cloneNode();inline.removeAttribute('id');m.append(inline,element('span',r.image.title+(r.image.page?' · PDF page '+r.image.page:''),'caption'));const jump=element('button','View in answer ↗','source-link');jump.onclick=()=>inline.scrollIntoView({behavior:'smooth',block:'center'});$('diagram').replaceChildren(element('p',r.image.title,'quiet'),jump)}
if(r.sources?.length){$('sources').replaceChildren();r.sources.forEach(s=>{const d=element('details',undefined,'source');d.append(element('summary','Page '+s.pages.join(', ')+' · '+s.score.toFixed(2)+' similarity'+(s.bm25!==undefined?' · BM25 '+s.bm25.toFixed(2):'')),element('p',s.text));$('sources').append(d)})}}
async function streamAnswer(body, message){
  const response=await fetch('/chat/stream',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!response.ok){const d=await response.json();throw Error(typeof d.detail==='string'?d.detail:'Request failed.');}
  if(!response.body)throw Error('Streaming is unavailable in this browser.');
  const reader=response.body.getReader(), decoder=new TextDecoder();
  let buffer='', shown='', result=null, draftStarted=false;
  const target=message.lastChild;
  const tag=message.querySelector('.tag');
  const paint=()=>new Promise(resolve=>requestAnimationFrame(()=>resolve()));
  async function event(line){
    if(!line.trim())return;
    const e=JSON.parse(line);
    if(e.type==='stage'){
      const labels={retrieving:'Finding relevant chapter passages…',generating:'Drafting the explanation…',verifying:'Checking the draft against the chapter…',diagram:'Finding a relevant diagram…'};
      const label=labels[e.stage]||'Processing…';
      status(label);
      if(!draftStarted)target.textContent=label;
      if(e.stage==='verifying'&&draftStarted){tag.textContent='✳  STILL TUTOR · DRAFT — CHECKING';}
    }else if(e.type==='draft'){
      if(!draftStarted){draftStarted=true;shown='';tag.textContent='✳  STILL TUTOR · DRAFT — NOT YET CHECKED';message.classList.add('live-draft');}
      shown+=e.text;
      renderMarkdown(target,shown);
      $('conversation').scrollTop=$('conversation').scrollHeight;
      await paint();
    }else if(e.type==='delta'){
      if(!draftStarted){tag.textContent='✳  STILL TUTOR · CHECKED RESPONSE';}
      shown+=e.text;renderMarkdown(target,shown);
      $('conversation').scrollTop=$('conversation').scrollHeight;
      // Yield to the browser between chunks, even if the network batches them.
      await new Promise(resolve=>setTimeout(resolve,24));
    }else if(e.type==='result'){
      result=e.result;
      tag.textContent='✳  STILL TUTOR';
      message.classList.remove('live-draft');
      renderMarkdown(target,result.answer);
    }else if(e.type==='error'){
      tag.textContent='✳  STILL TUTOR';message.classList.remove('live-draft');
      target.replaceChildren();throw Error(e.message);
    }
  }
  try{
    while(true){
      const {done,value}=await reader.read();
      buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});
      const lines=buffer.split('\n');buffer=lines.pop();
      for(const line of lines)await event(line);
      if(done){if(buffer.trim())await event(buffer);break;}
    }
  }finally{reader.releaseLock();}
  if(!result){tag.textContent='✳  STILL TUTOR';message.classList.remove('live-draft');throw Error('The answer stream ended unexpectedly.');}
  return result;
}
async function send(){const q=$('question').value.trim();if(!q||!topic||busy)return;busy=true;controls();renderLibrary();$('question').value='';$('count').textContent='0 / 500';add(q,'user');const m=add('Finding the relevant passages…','assistant');status('Searching chapter and preparing an answer');try{const r=await streamAnswer({topicId:topic.topicId,question:q,previousQuestion,mode:$('mode').value,liveDraft:$('liveDraft').checked},m);renderMarkdown(m.lastChild,r.answer);if(r.grounded && !/^(?:explain (?:it|this|that)|(?:give|show) (?:me )?(?:an? )?example|more|why\??$|how\??$|simplify|in simple words)/i.test(q))previousQuestion=q;showEvidence(r,m);status(r.grounded?(r.verification==='model_checked'?'Checked against chapter excerpts · '+(r.retrieval_mode==='hybrid'?'hybrid retrieval':'semantic retrieval'):'Retrieved chapter excerpts shown in the source panel.'):(r.verification==='rejected'?'The draft did not pass the evidence check.':'No supported answer found.'));}catch(e){m.querySelector('.tag').textContent='✳  STILL TUTOR';m.classList.remove('live-draft');m.lastChild.textContent=e.message;m.classList.add('error');status('Please try again.')}finally{busy=false;controls();renderLibrary();$('conversation').scrollTop=$('conversation').scrollHeight;$('question').focus()}}
$('uploadBtn').onclick=()=> $('file').click();$('file').onchange=e=>upload(e.target.files[0]);$('form').onsubmit=e=>{e.preventDefault();send()};$('question').oninput=()=>{$('count').textContent=$('question').value.length+' / 500';controls()};$('question').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}};$('clearBtn').onclick=()=>{previousQuestion=null;attachWelcome();resetInsight();status('');};attachWelcome();controls();load();
