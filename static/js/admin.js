document.addEventListener('DOMContentLoaded', function() {
  const infoEl = document.getElementById('info');
  const eventsContainer = document.getElementById('eventsContainer');
  const limitInput = document.getElementById('limitInput');
  const keepInput = document.getElementById('keepInput');

  async function loadInfo() {
    try {
      const res = await fetch('/admin/events/info');
      const j = await res.json();
      if (j.ok) {
        infoEl.innerHTML = `<strong>Event Seq:</strong> ${j.event_seq} &nbsp; <strong>In-memory:</strong> ${j.in_memory_history} &nbsp; <strong>Max:</strong> ${j.event_history_max}`;
      } else {
        infoEl.textContent = 'Failed to load info';
      }
    } catch (e) {
      infoEl.textContent = 'Error: ' + e;
    }
  }

  async function loadEvents() {
    const limit = parseInt(limitInput.value) || 200;
    eventsContainer.textContent = 'Loading...';
    try {
      const res = await fetch(`/admin/events?limit=${limit}`);
      const j = await res.json();
      if (!j.ok) {
        eventsContainer.textContent = 'Failed to load events';
        return;
      }
      const list = j.events || [];
      if (!list.length) {
        eventsContainer.textContent = 'No events';
        return;
      }
      const html = ['<table class="events-table"><thead><tr><th>Seq</th><th>Created</th><th>Payload</th></tr></thead><tbody>'];
      for (const ev of list) {
        const seq = ev.seq;
        const created = ev.created_at || '';
        const payload = JSON.stringify(ev.payload);
        html.push(`<tr><td>${seq}</td><td>${created}</td><td><pre>${escapeHtml(payload)}</pre></td></tr>`);
      }
      html.push('</tbody></table>');
      eventsContainer.innerHTML = html.join('\n');
    } catch (e) {
      eventsContainer.textContent = 'Error: ' + e;
    }
  }

  async function purgeAll() {
    if (!confirm('Purge all persisted events? This cannot be undone.')) return;
    await postPurge(0);
  }

  async function purgeKeep() {
    const k = parseInt(keepInput.value) || 0;
    if (!confirm(`Purge persisted events but keep newest ${k}?`)) return;
    await postPurge(k);
  }

  async function postPurge(keep) {
    try {
      const form = new FormData();
      form.append('keep', String(keep));
      const res = await fetch('/admin/events/purge', { method: 'POST', body: form });
      const j = await res.json();
      if (j.ok) {
        alert(`Purge completed. Deleted: ${j.deleted}`);
        await loadInfo();
        await loadEvents();
      } else {
        alert('Purge failed');
      }
    } catch (e) {
      alert('Error: ' + e);
    }
  }

  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  document.getElementById('refreshBtn').addEventListener('click', async () => { await loadInfo(); await loadEvents(); });
  document.getElementById('loadBtn').addEventListener('click', loadEvents);
  document.getElementById('purgeAllBtn').addEventListener('click', purgeAll);
  document.getElementById('purgeKeepBtn').addEventListener('click', purgeKeep);

  // Models checklist
  async function loadModels() {
    const container = document.getElementById('modelsContainer');
    container.textContent = 'Loading...';
    try {
      const res = await fetch('/admin/models/list');
      const j = await res.json();
      if (!j.ok) {
        container.textContent = 'Failed to load models';
        return;
      }
      const models = j.models || [];
      if (!models.length) {
        container.textContent = 'No candidate models';
        return;
      }
      const ul = document.createElement('ul');
      for (const m of models) {
        const li = document.createElement('li');
        li.innerHTML = `<code>${escapeHtml(m)}</code> `;
        const btn = document.createElement('button');
        btn.textContent = 'Fetch';
        btn.addEventListener('click', async () => {
          if (!confirm('Download model ' + m + ' into local models/?')) return;
          try {
            const form = new FormData(); form.append('model_id', m);
            const r = await fetch('/admin/models/fetch', { method: 'POST', body: form });
            const jj = await r.json();
            if (jj.ok) alert(jj.message || 'Started'); else alert('Failed: ' + (jj.error||''));
          } catch (e) { alert('Error: ' + e); }
        });
        li.appendChild(btn);
        ul.appendChild(li);
      }
      container.innerHTML = '';
      container.appendChild(ul);
    } catch (e) {
      container.textContent = 'Error: ' + e;
    }
  }

  document.getElementById('loadModelsBtn').addEventListener('click', loadModels);

  // initial load
  loadInfo();
  loadEvents();
});
