// Захоплення звуку зустрічі й мікрофона в Manifest V3: службовий воркер не має доступу до аудіо,
// тому цим займається невидима offscreen-сторінка. Нарізання - у спільному AudioPump.
//
// Звук вкладки після tabCapture перестає бути чутним користувачу, тому його треба відтворити назад;
// мікрофон, навпаки, глушимо, інакше людина чує власне відлуння.

const pumps = {};
let server = 'http://127.0.0.1:8750';
let sessionId = '';
let selfId = '';  // плитка самого користувача: його голосу у звуку вкладки немає

async function upload(blob, kind, offset) {
  try {
    await fetch(server + '/api/audio', {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav', 'X-Session-Id': sessionId, 'X-Source': kind,
                 'X-Offset': String(offset), 'X-Self': encodeURIComponent(selfId) },
      body: blob,
    });
  } catch (error) {
    chrome.runtime.sendMessage({ type: 'audio.error', error: String(error.message || error) });
  }
}

async function start(message) {
  server = message.server || server;
  sessionId = message.sessionId || '';
  selfId = message.selfId || '';
  const report = { tab: false, mic: false, 'помилки': [] };

  if (message.streamId) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: message.streamId } },
      });
      pumps.tab = new AudioPump({ stream, kind: 'tab', audible: true, onChunk: upload });
      report.tab = await pumps.tab.ready;
    } catch (error) {
      report['помилки'].push('звук вкладки: ' + (error.message || error));
    }
  }
  if (message.withMic) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true } });
      pumps.mic = new AudioPump({ stream, kind: 'mic', audible: false, onChunk: upload });
      report.mic = await pumps.mic.ready;
    } catch (error) {
      report['помилки'].push('мікрофон: ' + (error.message || error));
    }
  }
  return report;
}

function stop() {
  for (const key of Object.keys(pumps)) {
    pumps[key].stop();
    delete pumps[key];
  }
  return { ok: true };
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.target !== 'offscreen') return false;
  if (message.type === 'audio.start') { start(message).then(sendResponse); return true; }
  if (message.type === 'audio.stop') { sendResponse(stop()); return false; }
  if (message.type === 'audio.state') {
    sendResponse(Object.fromEntries(Object.entries(pumps).map(([kind, pump]) =>
      [kind, { стан: pump.context.state, шматків: pump.chunks }])));
    return false;
  }
  return false;
});
