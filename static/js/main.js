// UI helper functions: presets, saving, and DOM wiring
(function(){
  function insertPresetIntoFields(p){
    const vp = document.getElementById('video_prompt');
    const ap = document.getElementById('audio_prompt');
    if(vp) vp.value = p.video_prompt||'';
    if(ap) ap.value = p.audio_prompt||'';
  }

  async function saveCurrentPreset(){
    const name = (document.getElementById('preset_name').value||'').trim();
    if(!name){ alert('Preset name cannot be empty.'); return; }
    const form = new FormData();
    form.append('preset_name', name);
    form.append('video_prompt', document.getElementById('video_prompt').value||'');
    form.append('video_negative','');
    form.append('audio_prompt', document.getElementById('audio_prompt').value||'');
    form.append('audio_negative','');
    const r = await fetch('/save_preset',{method:'POST',body:form});
    if(r.ok) window.location.reload(); else alert('Failed to save preset.');
  }

  function populatePresetsList(){
    const listEl = document.getElementById('presetsList'); if(!listEl) return; listEl.innerHTML = '';
    if(!PRESETS || PRESETS.length===0){ listEl.innerHTML = '<div class="small">No presets saved yet.</div>'; return; }
    PRESETS.forEach(p=>{
      const row = document.createElement('div'); row.className='preset-item';
      const nameSpan = document.createElement('div'); nameSpan.className='preset-name'; nameSpan.textContent = p.name; nameSpan.title = p.name;
      const btn = document.createElement('button'); btn.type='button'; btn.textContent='Insert'; btn.onclick = ()=>{ insertPresetIntoFields(p); };
      const btns = document.createElement('div'); btns.className='preset-buttons'; btns.appendChild(btn);
      row.appendChild(nameSpan); row.appendChild(btns); listEl.appendChild(row);
    });
  }

  // Jobs UI
  async function fetchJobs(){
    try{
      const r = await fetch('/jobs');
      if(!r.ok) return;
      const jobs = await r.json();
      renderJobs(jobs);
    }catch(e){ console.error('fetchJobs', e); }
  }

  function renderJobs(jobs){
    const container = document.getElementById('jobsContainer'); if(!container) return;
    container.innerHTML = '';
    if(!jobs || jobs.length===0){ container.innerHTML = '<div class="small">No jobs yet.</div>'; return; }
    jobs.forEach(j=>{
      const row = document.createElement('div'); row.className='job-item';
      const title = document.createElement('div'); title.className='job-id'; title.textContent = j.job_id;
      const status = document.createElement('div'); status.className='job-status'; status.textContent = `${j.status} (${j.progress || 0}%)`;
      const message = document.createElement('div'); message.className='job-message'; message.textContent = j.message || '';
      const links = document.createElement('div'); links.className='job-links';
      if(j.result && j.result.combined){
        const a = document.createElement('a'); a.href = j.result.combined; a.textContent = 'Result'; a.target='_blank'; links.appendChild(a);
      }
      const actions = document.createElement('div'); actions.className='job-actions';
      const cancel = document.createElement('button'); cancel.type='button'; cancel.textContent='Cancel';
      cancel.onclick = ()=>{ cancelJob(j.job_id); };
      // disable cancel if finished
      if(['completed','failed','cancelled'].includes(j.status)) cancel.disabled = true;
      actions.appendChild(cancel);

      row.appendChild(title); row.appendChild(status); row.appendChild(message); row.appendChild(links); row.appendChild(actions);
      container.appendChild(row);
    });
  }

  async function cancelJob(jobId){
    try{
      const form = new FormData(); form.append('job_id', jobId);
      const r = await fetch('/cancel_job',{method:'POST', body: form});
      if(!r.ok){ const txt = await r.text(); alert('Cancel failed: '+txt); }
      // refresh jobs
      setTimeout(fetchJobs, 500);
    }catch(e){ console.error('cancelJob', e); }
  }

  document.addEventListener('DOMContentLoaded', ()=>{
    try{
      populatePresetsList();
      const label = document.getElementById('currentModelLabel'); if(label) label.textContent = (typeof currentModelName !== 'undefined' ? currentModelName : 'None');
      const saveBtn = document.getElementById('savePresetBtn'); if(saveBtn) saveBtn.addEventListener('click', saveCurrentPreset);
      // refresh model list periodically so downloaded local models appear without restart
      async function refreshModelOptions(){
        try{
          const r = await fetch('/models/list');
          if(!r.ok) return;
          const j = await r.json();
          const models = j.models || [];
          const sel = document.getElementById('video_model');
          if(!sel) return;
          const cur = sel.value;
          sel.innerHTML = '';
          models.forEach(m=>{
            const opt = document.createElement('option'); opt.value = m; opt.textContent = m; if(m===cur) opt.selected = true; sel.appendChild(opt);
          });
          const label = document.getElementById('currentModelLabel'); if(label) label.textContent = (typeof currentModelName !== 'undefined' ? currentModelName : (models[0]||'None'));
        }catch(e){ console.warn('refreshModelOptions', e); }
      }
      // initial and periodic refresh
      refreshModelOptions();
      setInterval(refreshModelOptions, 15000);
      // Prefer SSE streaming for live job updates
      try{
        // Maintain local jobs list to apply deltas
        window._jobs = [];
        const evt = new EventSource('/events/all');
        evt.onmessage = function(e){
          try{
            // SSE sends either full or delta payloads, and occasional heartbeat comments
            const parsed = JSON.parse(e.data);
            if(parsed.type === 'full'){
              window._jobs = parsed.jobs || [];
              renderJobs(window._jobs);
            } else if(parsed.type === 'delta'){
              // apply added_or_updated
              const add = parsed.added_or_updated || [];
              const rem = parsed.removed || [];
              // index existing
              const map = {};
              (window._jobs || []).forEach(j=>{ map[j.job_id]=j; });
              add.forEach(j=>{ map[j.job_id] = j; });
              rem.forEach(id=>{ delete map[id]; });
              // rebuild array preserving order (simple insertion ordering)
              window._jobs = Object.keys(map).map(k=>map[k]);
              renderJobs(window._jobs);
            } else if(parsed.error){
              console.warn('SSE payload error', parsed.error);
            }
          }catch(err){ console.error('SSE parse', err); }
        };
        evt.onerror = function(err){ console.warn('SSE error', err); /* fallback to polling */ fetchJobs(); setInterval(fetchJobs, 3000); };
      }catch(sseErr){
        // Fallback to polling
        fetchJobs();
        setInterval(fetchJobs, 3000);
      }
    }catch(e){ console.error(e); }
  });

  window.insertPresetIntoFields = insertPresetIntoFields;
  window.saveCurrentPreset = saveCurrentPreset;
})();
