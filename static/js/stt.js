(function(){
  function makeMessageId(){ return 'msg_' + Date.now() + '_' + Math.random().toString(36).slice(2,9); }
  let mediaRecorder=null, audioChunks=[], isRecording=false, isSending=false;

  window.startRecording = async function(){
    if(isRecording) return;
    audioChunks = [];
    try{
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const options = { mimeType: 'audio/webm' };
      mediaRecorder = new MediaRecorder(stream, options);
      mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
      mediaRecorder.start();
      isRecording = true;
      const sb = document.getElementById('startMicBtn'); if (sb) sb.disabled = true;
      const stopb = document.getElementById('stopSendMicBtn'); if (stopb) stopb.disabled = false;
    } catch(e){
      console.error(e);
      alert('Microphone access failed: ' + e.message);
    }
  };

  window.stopAndSend = async function(){
    if(!isRecording || isSending) return;
    isSending = true;
    try{
      mediaRecorder.stop();
      isRecording = false;
      // small delay to ensure dataavailable events fire
      await new Promise(r=> setTimeout(r, 250));
      const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
      const form = new FormData();
      form.append('file', audioBlob, 'recording.webm');
      const modelSizeEl = document.getElementById('sttModelSize');
      form.append('model_size', modelSizeEl ? modelSizeEl.value : 'small');

      const resp = await fetch('/stt', { method: 'POST', body: form });
      if(!resp.ok){
        const txt = await resp.text();
        alert('Transcription failed: ' + txt);
        return;
      }
      const data = await resp.json();
      if(data && data.text !== undefined){
        const ap = document.getElementById('audio_prompt');
        if(ap) ap.value = (ap.value ? ap.value + '\n' : '') + data.text;
      }
    } catch(e){
      console.error(e);
      alert('Error sending recording: ' + e.message);
    } finally{
      audioChunks = [];
      isSending = false;
      const sb = document.getElementById('startMicBtn'); if (sb) sb.disabled = false;
      const stopb = document.getElementById('stopSendMicBtn'); if (stopb) stopb.disabled = true;
    }
  };

})();
