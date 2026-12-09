// Сторінка запису живе в origin самого розширення - тому їй доступні і камера, і локальний сервіс
// без обхідних шляхів через контент-скрипт (сторінка Meet своїм CSP такий запит до 127.0.0.1 заблокувала б).

const SERVER = new URLSearchParams(location.search).get('server') || 'http://127.0.0.1:8750';
const SESSION = new URLSearchParams(location.search).get('session') || 'manual';
const SECONDS = 60;

const view = document.getElementById('view');
const bar = document.getElementById('bar');
const timer = document.getElementById('timer');
const errorBox = document.getElementById('error');
const openLink = document.getElementById('open');

const STEPS = [
  ['camera', 'камера увімкнена'],
  ['record', 'запис 60 секунд'],
  ['upload', 'надсилання на локальний сервіс'],
  ['prep', 'кадри, маски, трекінг обличчя'],
  ['train', 'навчання моделі'],
  ['done', 'аватар готовий'],
];
let state = {};

function renderSteps() {
  document.getElementById('steps').innerHTML = STEPS.map(([key, label]) => {
    const value = state[key] || '';
    return `<div class="step ${value}"><span class="dot"></span><span>${label}</span></div>`;
  }).join('');
}

function setStep(key, value) {
  state[key] = value;
  renderSteps();
}

async function call(path, payload) {
  const options = payload
    ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    : {};
  const response = await fetch(SERVER + path, options);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

document.getElementById('camera').onclick = async () => {
  errorBox.textContent = '';
  try {
    view.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false,
    });
    setStep('camera', 'done');
    document.getElementById('record').disabled = false;
  } catch (error) {
    errorBox.textContent = 'камера недоступна: ' + error.message
      + '. Якщо ви зараз у зустрічі, Meet може тримати камеру - спробуйте після дзвінка або виберіть іншу камеру в системі.';
    setStep('camera', 'fail');
  }
};

document.getElementById('record').onclick = () => {
  const chunks = [];
  const recorder = new MediaRecorder(view.srcObject, { videoBitsPerSecond: 6e6 });
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => upload(new Blob(chunks, { type: 'video/webm' }));
  recorder.start();
  setStep('record', 'active');
  document.getElementById('record').disabled = true;
  document.getElementById('camera').disabled = true;

  let left = SECONDS;
  timer.textContent = left;
  const countdown = setInterval(() => {
    left -= 1;
    timer.textContent = left;
    bar.style.width = `${100 * (SECONDS - left) / SECONDS}%`;
    if (left <= 0) {
      clearInterval(countdown);
      recorder.stop();
      setStep('record', 'done');
    }
  }, 1000);
};

async function upload(blob) {
  setStep('upload', 'active');
  timer.textContent = Math.round(blob.size / 1e6) + ' МБ';
  try {
    const saved = await (await fetch(SERVER + '/api/capture', {
      method: 'POST', headers: { 'X-Session-Id': SESSION }, body: blob,
    })).json();
    setStep('upload', 'done');
    const build = await call('/api/avatar/build', { session_id: SESSION, 'запис': saved['запис'], dfov: 58 });
    if (build.error) throw new Error(build.error);
    setStep('prep', 'active');
    poll(build['завдання']);
  } catch (error) {
    errorBox.textContent = 'не вдалося надіслати запис: ' + error.message
      + '. Переконайтесь, що сервіс запущено (start_server.bat).';
    setStep('upload', 'fail');
  }
}

// Стан завдання сервіс пише у файл, тож опитуємо раз на 10 секунд - збірка триває хвилини, не секунди.
function poll(jobId) {
  const started = Date.now();
  const tick = async () => {
    try {
      const { jobs } = await call('/api/avatar/jobs');
      const job = (jobs || {})[jobId] || {};
      const minutes = Math.floor((Date.now() - started) / 60000);
      timer.textContent = minutes + ' хв';
      if (job['стан'] === 'навчання') { setStep('prep', 'done'); setStep('train', 'active'); }
      if (job['стан'] === 'готово') {
        setStep('prep', 'done'); setStep('train', 'done'); setStep('done', 'done');
        openLink.href = `${SERVER}/avatar/${jobId}`;
        openLink.style.display = 'block';
        document.getElementById('hint').textContent = 'Готово. Модель і всі матеріали - за кнопкою нижче.';
        return;
      }
      if (job['стан'] === 'помилка') {
        setStep('train', 'fail');
        errorBox.textContent = 'збірка не вдалася: ' + (job['повідомлення'] || job['код'] || 'див. лог сервісу');
        return;
      }
      setTimeout(tick, 10000);
    } catch (error) {
      setTimeout(tick, 15000);
    }
  };
  tick();
}

renderSteps();
