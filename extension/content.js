// Склейка для Google Meet: чекає появи зустрічі, монтує панель, знімає кадри з плиток, читає субтитри,
// відкриває сторінку запису 3D-аватара. DOM Meet недокументований і міняється, тому все написано захищено,
// а кнопка «?» показує, що саме знайдено на сторінці - це перше, що варто подивитись, якщо щось не працює.

const ask = (message) => new Promise((resolve) => {
  if (!chrome.runtime || !chrome.runtime.id) {
    return resolve({ error: 'розширення перезавантажено - оновіть вкладку Meet', invalidated: true });
  }
  try {
    chrome.runtime.sendMessage(message, (response) => {
      const failure = chrome.runtime.lastError;
      resolve(failure ? { error: failure.message } : (response || { error: 'порожня відповідь' }));
    });
  } catch (error) {
    const text = String((error && error.message) || error);
    resolve({ error: text, invalidated: /context invalidated/i.test(text) });
  }
});

let panel = null;
let capture = null;
let running = false;
let liveTimer = null;
let healthTimer = null;
let mode = 'self';
let speechOn = false;
let recordOn = false;  // зберігати кадри розмови для аватара  // локальне розпізнавання мови замість субтитрів Meet
let captionStrategy = 'не шукали';
const knownNames = {};
const sentCaptions = new Set();

function handleBroken(result) {
  if (!result || !result.invalidated) return false;
  running = false;
  if (capture) capture.stop();
  clearInterval(liveTimer);
  clearInterval(healthTimer);
  if (panel) {
    panel.setHealth('danger', 'зв\u02bcязок втрачено');
    panel.setStatus('', 'розширення перезавантажено - оновіть вкладку Meet (F5)');
  }
  return true;
}

function inMeeting() {
  // адреса зустрічі виглядає як /abc-defg-hij; /home, /landing тощо - це ще не зустріч
  return /^\/[a-z]{3,4}-[a-z]{3,4}-[a-z]{3,4}/i.test(location.pathname) || !!document.querySelector('video');
}

// --- субтитри: три стратегії, бо стабільного селектора Meet не дає ---
const captionChanges = new Map();
new MutationObserver((mutations) => {
  for (const mutation of mutations) {
    const node = mutation.target.nodeType === 3 ? mutation.target.parentElement : mutation.target;
    const box = node && node.closest && node.closest('div');
    if (!box) continue;
    const rect = box.getBoundingClientRect();
    const text = (box.innerText || '').trim();
    if (rect.top < window.innerHeight * 0.45 || text.length < 10 || !text.includes(' ')) continue;
    captionChanges.set(box, (captionChanges.get(box) || 0) + 1);
  }
}).observe(document.documentElement, { subtree: true, childList: true, characterData: true });

function captionContainer() {
  const byLabel = [...document.querySelectorAll('[aria-label]')]
    .find((element) => /captions|субтитр|підпис/i.test(element.getAttribute('aria-label') || '')
      && (element.innerText || '').trim().length > 5);
  if (byLabel) { captionStrategy = 'aria-label'; return byLabel; }
  const byRole = [...document.querySelectorAll('[role="region"], [role="log"]')]
    .find((element) => (element.innerText || '').trim().length > 10 && element.querySelectorAll('div').length > 1);
  if (byRole) { captionStrategy = 'role=region/log'; return byRole; }
  let best = null;
  let bestCount = 4;
  for (const [box, count] of captionChanges) {
    if (count > bestCount && document.contains(box)) { best = box; bestCount = count; }
  }
  if (best) { captionStrategy = `спостереження (${bestCount} змін тексту)`; return best; }
  captionStrategy = 'не знайдено (увімкніть субтитри кнопкою CC)';
  return null;
}

function readCaptions() {
  const container = captionContainer();
  if (!container) return;
  for (const block of container.querySelectorAll('div')) {
    const text = (block.innerText || '').trim();
    if (text.length < 4 || text.length > 600) continue;
    const parts = text.split('\n').map((line) => line.trim()).filter(Boolean);
    if (parts.length < 2) continue;
    const key = parts[0] + '|' + parts.slice(1).join(' ');
    if (sentCaptions.has(key)) continue;
    sentCaptions.add(key);
    if (sentCaptions.size > 500) sentCaptions.clear();
    ask({ type: 'caption', payload: { speaker: parts[0], text: parts.slice(1).join(' '), ts: Date.now() } });
  }
}

// --- діагностика ---
function diagnostics() {
  const videos = [...document.querySelectorAll('video')];
  const lines = [
    'FaceInsight 0.3.0 · ' + (chrome.runtime && chrome.runtime.id ? 'звʼязок із розширенням є' : 'контекст втрачено'),
    'URL: ' + location.href + (inMeeting() ? ' (зустріч)' : ' (не зустріч)'),
    'режим: ' + mode + (panel.selfId ? ', моя плитка: ' + panel.selfId : ', моя плитка не вибрана'),
    'відео на сторінці: ' + videos.length,
    ...videos.slice(0, 8).map((video, index) => {
      const rect = video.getBoundingClientRect();
      return `  [${index}] ${video.videoWidth}x${video.videoHeight} на екрані ${Math.round(rect.width)}x${Math.round(rect.height)}`
        + ` пауза=${video.paused} ім\u02bcя="${capture ? capture.participantName(video) : '?'}"`;
    }),
    'субтитри: ' + captionStrategy,
    'зразок: "' + ((captionContainer() || {}).innerText || '').trim().replace(/\n/g, ' | ').slice(0, 160) + '"',
    'надіслано реплік із субтитрів: ' + sentCaptions.size,
    'запис кадрів для аватара: ' + (recordOn ? 'увімкнено' : 'вимкнено'),
  ];
  panel.showDiagnostics(lines.join('\n'));
  ask({ type: 'health' }).then((health) => {
    lines.push('сервіс: ' + JSON.stringify(health));
    panel.lastDiagnostics = lines.join('\n');
  });
}

// --- стан сервісу у шапці ---
async function checkHealth() {
  const health = await ask({ type: 'health' });
  if (handleBroken(health)) return false;
  const dash = panel.el('dash');
  if (dash && health && health.server) dash.href = health.server + '/';
  if (!health || health.error) {
    panel.setHealth('danger', 'сервіс офлайн');
    panel.setStatus('', 'запустіть G:\\faceinsight\\start_server.bat і натисніть «Почати аналіз»');
    return false;
  }
  panel.setHealth('ok', running ? 'аналіз іде' : 'сервіс готовий');
  return true;
}

// --- сесія ---
async function start() {
  if (!inMeeting()) {
    panel.setStatus('', 'це ще не зустріч - відкрийте саму зустріч');
    return;
  }
  if (!await checkHealth()) return;
  if (mode === 'all' && !confirm([
      'Аналіз інших учасників дозволено лише з їхньої явної згоди.',
      'Акт ЄС про ШІ забороняє висновки про емоції людей на роботі та в навчанні.',
      'Усі присутні попереджені й погодились?',
    ].join('\n\n'))) {
    panel.setStatus('', 'скасовано: немає згоди учасників');
    return;
  }
  const session = await ask({
    type: 'session.start', meetId: location.pathname.replace(/^\//, ''),
    title: document.title, consentMode: mode === 'all' ? 'all-consented' : 'self',
  });
  if (handleBroken(session)) return;
  if (!session || session.error) {
    panel.setStatus('', 'сервіс відмовив: ' + (session && session.error));
    return;
  }
  running = true;
  Object.keys(knownNames).forEach((key) => delete knownNames[key]);
  sentCaptions.clear();
  panel.setRunning(true);
  panel.setResult([]);
  panel.setHealth('ok', 'аналіз іде');
  panel.setStatus(mode === 'self' && !panel.selfId
    ? 'позначте свою плитку кнопкою «це я» - решта не аналізується' : '');
  // кадри пишемо завжди: саме заради 3D людина й натискає кнопку
  recordOn = true;
  capture.size = 720;
  panel.setRecord(true, '', 0);
  capture.start();
  panel.startCalibration();
  startAudio();
  liveTimer = setInterval(() => { readCaptions(); refreshLive(); }, 3000);
}

// --- звук ---
let micPump = null;

// Ім'я для реплік із мікрофона: мікрофон - це завжди сам користувач. Беремо плитку «це я»; якщо її не
// позначили, а в аналізі одна людина - то це вона; інакше чесне «я».
function selfName() {
  if (panel.selfId && panel.history[panel.selfId]) return panel.history[panel.selfId].name || 'я';
  const people = Object.values(panel.history).filter((entry) => entry.last && entry.last.found);
  return mode === 'self' && people.length === 1 ? (people[0].name || 'я') : 'я';
}

async function startAudio() {
  // 1. власний мікрофон - без жодного запиту, бо зустріч його вже відкрила
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true } });
    let chunks = 0;
    micPump = new AudioPump({
      stream, kind: 'mic', audible: false,
      onChunk: async (blob, kind, offset) => {
        const buffer = await blob.arrayBuffer();
        let binary = '';
        const bytes = new Uint8Array(buffer);
        for (let i = 0; i < bytes.length; i += 1) binary += String.fromCharCode(bytes[i]);
        await ask({ type: 'audio.chunk', kind, offset, wav: btoa(binary), speaker: selfName() });
        panel.setSpeech(true, '', (chunks += 1));
      },
    });
    const contextState = await micPump.ready;
    report('мікрофон відкрито, AudioContext: ' + contextState);
    speechOn = true;
    panel.setSpeech(true, '', 0);
    // Через 30 с перевіряємо, чи щось реально пішло: інакше «мова» зелена, а реплік немає, і ніхто не знає чому
    const pump = micPump;
    setTimeout(() => {
      if (pump !== micPump || !pump) return;
      if (!pump.chunks) {
        report(`мікрофон: за 30 с жодного шматка; блоків ${pump.blocks || 0}, пік ${(pump.loudest || 0).toFixed(4)}, `
          + `AudioContext ${pump.context.state}`);
      }
    }, 30000);
  } catch (error) {
    report('мікрофон: ' + (error.name || '') + ' ' + (error.message || error));
    panel.setStatus('', 'мікрофон недоступний: ' + (error.message || error));
  }
  // 2. голоси інших - лише якщо Chrome уже дав доступ до звуку вкладки
  const tab = await ask({ type: 'audio.start', withMic: false, quiet: true, selfId: panel.selfId || '' });
  report('звук вкладки: ' + JSON.stringify(tab || {}));
  if (tab && tab.tab === 'running') {
    panel.setStatus('розпізнаю вашу мову і голоси інших');
  } else if (micPump) {
    panel.setStatus('розпізнаю вашу мову · щоб чути інших - Alt+Shift+M');
  }
}

// Подія звуку в лог сервісу - щоб розібратись у збої з реальної зустрічі, а не вгадувати.
function report(text) {
  ask({ type: 'log', text, session: panel.lastSession || '' }).catch(() => {});
}

function stopAudio() {
  if (micPump) { micPump.stop(); micPump = null; }
  speechOn = false;
  panel.setSpeech(false);
  return ask({ type: 'audio.stop' });
}

async function stop() {
  await stopAudio();
  panel.stopCalibration();
  running = false;
  capture.stop();
  clearInterval(liveTimer);
  const result = await ask({ type: 'session.stop' });
  panel.setRunning(false);
  panel.setHealth('ok', 'сервіс готовий');
  const sessionId = result && result.summary && result.summary.session_id;
  const page = (result && result.reportUrl) || '';
  if (!sessionId) {
    panel.setStatus('', 'сесію зупинено, але підсумку немає');
    return;
  }
  panel.lastSession = sessionId;
  panel.setStatus('сесію завершено');
  // Аватари вже запустив сервер - кожному, у кого справді збереглися кадри. Панель лише стежить.
  const builds = (result && result['аватари']) || [];
  if (builds.length) {
    panel.setResult([{ label: 'Звіт по зустрічі', href: page, hint: 'збираю 3D…' }]);
    watchAvatars(page, builds.map((item) => item['завдання']));
  } else {
    panel.setResult([{ label: 'Звіт по зустрічі', href: page, hint: 'аналітика готова' }]);
    panel.setSteps('3D-аватар не збираю', [
      'ні в кого з учасників не набралось 60 кадрів з обличчям - це близько 15 секунд у кадрі',
      'аналітика, увага й стенограма у звіті вже є',
    ]);
  }
}

// Збірка аватара зі щойно записаних кадрів і стеження за нею. Етапи приходять з сервісу, тому в панелі
// видно «трекінг», «навчання», «3D-сцена», а не мовчазне очікування на кілька хвилин.
const BUILD_STAGE = {
  'у черзі': 'стаю в чергу', 'конвертація': 'готую відео', 'збірка': 'готую кадри',
  'підготовка': 'готую кадри', 'відсів': 'відсіваю кадри без обличчя', 'трекінг': 'шукаю рухи голови',
  'навчання': 'навчаю модель', 'метрики': 'рахую якість', '3D-сцена': 'збираю 3D-сцену',
};

// Стежимо за всіма збірками зустрічі разом: людині важливо одне - коли можна відкрити звіт із 3D.
// Збірки йдуть по черзі, тож показуємо етап поточної й скільки лишилось.
function watchAvatars(page, jobIds) {
  const row = (hint, label = 'Звіт по зустрічі') => panel.setResult([{ label, href: page, hint }]);
  const watch = setInterval(async () => {
    const states = await Promise.all(jobIds.map((jobId) => ask({ type: 'avatar.state', jobId })));
    const stages = states.map((state) => (state && state['стан']) || 'у черзі');
    const done = stages.filter((stage) => stage === 'готово').length;
    const failed = stages.filter((stage) => stage === 'помилка').length;
    if (done + failed === jobIds.length) {
      clearInterval(watch);
      if (done) {
        row('готово', 'Відкрити звіт і 3D-аватар');
        panel.setStatus('звіт готовий - аналітика й 3D на одній сторінці');
      } else {
        row('3D не вдалося');
      }
      return;
    }
    const active = stages.find((stage) => stage !== 'готово' && stage !== 'помилка' && stage !== 'у черзі')
      || 'у черзі';
    const left = jobIds.length - done - failed;
    row((BUILD_STAGE[active] || active) + (jobIds.length > 1 ? ` · лишилось ${left} з ${jobIds.length}` : ''));
  }, 15000);
}

async function refreshLive() {
  const live = await ask({ type: 'live' });
  if (handleBroken(live)) return;
  if (live && !live.error) panel.renderTopics(live['теми'], live['останні репліки']);
}

// Стан захоплення звуку людською мовою: «running» означає, що звук реально тече.
function describeAudio(result) {
  const parts = [];
  if (result.tab === 'running') parts.push('звук зустрічі');
  if (result.mic === 'running') parts.push('ваш мікрофон');
  return parts.length ? 'розпізнаю: ' + parts.join(' + ') : 'звук не захоплено';
}

// Chrome вимагає двох різних дозволів, і кожен дається своїм жестом. Текст помилки людині нічого не
// каже, тому перетворюємо його на конкретні кроки - рівно ті, яких бракує.
function audioSteps(result) {
  const errors = (result['помилки'] || []).join(' ');
  const steps = [];
  if (result.tab !== 'running') {
    if (/active stream/i.test(errors)) steps.push('оновіть вкладку Meet (F5) - на ній висить старий захват');
    else steps.push('натисніть Alt+Shift+M (або іконку FaceInsight біля адресного рядка) - Chrome дає доступ до звуку вкладки лише за таким жестом');
  }
  if (result.mic !== 'running') {
    steps.push(/Permission|NotAllowed|dismissed/i.test(errors)
      ? 'на вкладці «дозвіл на мікрофон», що відкрилась, натисніть «Дозволити»'
      : 'дозвольте мікрофон, якщо Chrome запитає');
  }
  if (steps.length) steps.push('поверніться сюди й натисніть «Мова» ще раз');
  return steps;
}

// Єдина точка показу результату вмикання звуку: або працює, або видно, що саме зробити.
function showAudio(result) {
  const steps = audioSteps(result);
  const live = result.tab === 'running' || result.mic === 'running';
  panel.setSpeech(live, '');
  if (live) panel.setStatus(describeAudio(result));
  if (steps.length) panel.setSteps(live ? 'Чути не все' : 'Щоб почути мову, лишилось', steps);
  return live;
}

// Раз на 10 секунд показуємо, скільки шматків звуку пішло на розпізнавання - якщо нуль,
// значить тиша або захоплення насправді не працює, і це видно одразу, а не наприкінці зустрічі.
let audioTimer = null;
function watchAudio() {
  clearInterval(audioTimer);
  audioTimer = setInterval(async () => {
    if (!speechOn) { clearInterval(audioTimer); return; }
    const state = await ask({ type: 'audio.state' });
    if (!state || state.error || !state.active) return;
    const chunks = Object.entries(state).filter(([key]) => key !== 'active')
      .reduce((sum, [, value]) => sum + (value['шматків'] || 0), 0);
    panel.setSpeech(true, '', chunks);
    if (!chunks) panel.setStatus('звук іде, але поки сама тиша - розпізнавання чекає на мову');
  }, 10000);
}

// Відповідь на клік по іконці розширення: воркер уже увімкнув захоплення, нам лишилось показати стан.
chrome.runtime.onMessage.addListener((message) => {
  if (message.type !== 'audio.started' || !panel) return;
  const result = message.result || {};
  if (result.error) { panel.setStatus('', 'звук: ' + result.error); return; }
  if (result['зупинено']) { speechOn = false; panel.setSpeech(false, 'розпізнавання зупинено'); return; }
  speechOn = showAudio(result);
  if (speechOn) watchAudio();
});

// --- монтування ---
function mount() {
  if (panel) return;
  panel = new FaceInsightPanel({ cssUrl: chrome.runtime.getURL('theme.css') });
  capture = new FaceInsightCapture({
    fps: 4,
    size: 320,
    onTiles(tiles) {
      if (!running) return;
      for (const tile of tiles) {
        if (knownNames[tile.id] !== tile.name) {
          knownNames[tile.id] = tile.name;
          ask({ type: 'participant', payload: { participant_id: tile.id, display_name: tile.name, consent: true } });
        }
      }
    },
    async sendFrame(payload) {
      if (!running) return;
      if (mode === 'self' && panel.selfId && payload.participant_id !== panel.selfId) return;
      const result = await ask({ type: 'frame', payload: { ...payload, record: recordOn } });
      if (handleBroken(result)) return;
      if (result && !result.error && !result.skipped) {
        panel.pushFrame(payload.participant_id, payload.name, result);
        if (recordOn) panel.setRecord(true, '', (panel.recorded || 0) + 1);
      }
      if (result && result.error) panel.setStatus('', 'сервіс: ' + result.error);
    },
  });

  panel.onToggle = () => (running ? stop() : start());
  panel.onDiagnostics = diagnostics;
  panel.onAvatar = () => ask({ type: 'openRecorder' });
  panel.onSpeech = () => (speechOn ? stopAudio() : startAudio());
  panel.onMode = (value) => {
    mode = value;
    panel.setStatus(value === 'self' ? 'аналізується лише ваша плитка' : 'аналізуються всі учасники - потрібна їхня згода');
  };
  panel.onSelf = (participantId) => chrome.storage.local.set({ selfTile: participantId });
  panel.onRename = (participantId, name) => {
    FaceInsightCapture.manualNames[participantId] = name;
    knownNames[participantId] = name;
    chrome.storage.local.set({ ['name:' + participantId]: name });
    ask({ type: 'participant', payload: { participant_id: participantId, display_name: name, consent: true } });
  };
  panel.onMove = (left, top) => chrome.storage.local.set({ panelLeft: left, panelTop: top });

  try {
    chrome.storage.local.get(null).then((saved) => {
      for (const [key, value] of Object.entries(saved)) {
        if (key.startsWith('name:')) FaceInsightCapture.manualNames[key.slice(5)] = value;
      }
      if (saved.selfTile) panel.selfId = saved.selfTile;
      panel.setPosition(saved.panelLeft, saved.panelTop);
    });
  } catch (error) {
    panel.setStatus('', 'оновіть вкладку Meet (F5)');
  }

  checkHealth();
  healthTimer = setInterval(checkHealth, 15000);
}

// Meet - односторінковий застосунок: UI зустрічі з'являється пізніше за скрипт, а між лобі й дзвінком
// сторінка не перезавантажується. Тому чекаємо появи відео й стежимо за змінами адреси.
let lastPath = location.pathname;
setInterval(() => {
  if (inMeeting() || document.querySelector('[data-meeting-title]')) mount();
  if (location.pathname !== lastPath) {
    lastPath = location.pathname;
    if (running) stop();
  }
}, 1500);
if (inMeeting()) mount();
