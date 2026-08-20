const log = document.getElementById('log');
const form = document.getElementById('composer');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('sendBtn');
const statusDot = document.getElementById('statusDot');
const hudMeta = document.getElementById('hudMeta');

function addEntry(role, text) {
  const entry = document.createElement('div');
  entry.className = `log-entry ${role}`;
  const tag = document.createElement('span');
  tag.className = 'tag';
  tag.textContent = { user: 'YOU', model: 'CORE', system: 'SYS', error: 'ERR' }[role] || role.toUpperCase();
  const body = document.createElement('span');
  body.className = 'text';
  body.textContent = text;
  entry.appendChild(tag);
  entry.appendChild(body);
  log.appendChild(entry);
  log.scrollTop = log.scrollHeight;
  return body;
}

async function checkHealth() {
  try {
    const res = await fetch('/health');
    const data = await res.json();
    if (data.model_loaded) {
      statusDot.classList.add('online');
      hudMeta.textContent = 'checkpoint online';
      fetchInfo();
    } else {
      statusDot.classList.add('error');
      hudMeta.textContent = 'no checkpoint loaded';
    }
  } catch {
    statusDot.classList.add('error');
    hudMeta.textContent = 'uplink unreachable';
  }
}

async function fetchInfo() {
  try {
    const res = await fetch('/api/info');
    const data = await res.json();
    const params = data.total_params ? `${(data.total_params / 1e6).toFixed(1)}M params` : '';
    hudMeta.textContent = `step ${data.step} · ${params}`;
  } catch { /* health already reported the failure */ }
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const prompt = promptEl.value.trim();
  if (!prompt) return;

  addEntry('user', prompt);
  promptEl.value = '';
  promptEl.style.height = 'auto';
  sendBtn.disabled = true;

  const modelEntry = document.createElement('div');
  modelEntry.className = 'log-entry model';
  const tag = document.createElement('span');
  tag.className = 'tag';
  tag.textContent = 'CORE';
  const body = document.createElement('span');
  body.className = 'text';
  modelEntry.appendChild(tag);
  modelEntry.appendChild(body);
  log.appendChild(modelEntry);
  log.scrollTop = log.scrollHeight;

  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, max_new_tokens: 120, temperature: 0.8, top_k: 40 }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'request failed');
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // SSE frames are separated by a blank line
      const frames = buffer.split('\n\n');
      buffer = frames.pop(); // last (possibly incomplete) frame stays in buffer

      for (const frame of frames) {
        if (frame.startsWith('event: done')) {
          modelEntry.classList.add('done');
        } else if (frame.startsWith('event: error')) {
          const msg = frame.split('data: ')[1] || 'generation error';
          body.textContent += `\n[error: ${msg}]`;
          modelEntry.classList.add('done');
        } else if (frame.startsWith('data: ')) {
          const piece = frame.slice(6).replace(/\\n/g, '\n');
          body.textContent += piece;
          log.scrollTop = log.scrollHeight;
        }
      }
    }
  } catch (err) {
    body.textContent += `\n[connection error: ${err.message}]`;
  } finally {
    modelEntry.classList.add('done');
    sendBtn.disabled = false;
    promptEl.focus();
  }
});

promptEl.addEventListener('input', () => {
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 120) + 'px';
});

promptEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

checkHealth();
