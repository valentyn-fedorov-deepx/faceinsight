// Панель FaceInsight: єдиний компонент для Meet і тестових сторінок. Живе в Shadow DOM, стилі - з theme.css,
// щоб інтерфейс Meet не впливав на панель, а панель не впливала на Meet.
//
// Стани, які панель має показувати чесно: сервіс недоступний, не зустріч, йде калібрування нейтралі,
// сесія активна, зв'язок із розширенням втрачено. Кожен із них має свій текст і колір, щоб користувач
// не гадав, чому немає чисел.

const EMOTION_COLORS = {
  'радість': '#4ade80', 'сум': '#60a5fa', 'здивування': '#fbbf24', 'страх': '#c084fc',
  'гнів': '#f87171', 'огида': '#a3e635', 'презирство': '#fb923c', 'нейтральність': '#94a3b8',
  'немає обличчя': '#475569', 'профіль': '#334155',
};
const ZONE_LABEL = { 'екран': 'в екран', 'ліворуч': 'ліворуч', 'праворуч': 'праворуч', 'вгору': 'вгору', 'вниз': 'вниз' };
const GAZE_SPAN = 45;   // градусів від центру, які вміщає карта погляду
const SCREEN_HALF = [22, 14];  // півкути екрана - та сама модель, що в сервісі (SCREEN_HALF_DEG) і в 3D
const GAZE_TRAIL = 40;  // скільки останніх точок показувати слідом

// Маленька карта погляду: прямокутник - уявний екран, крапка - куди людина дивиться зараз,
// хвіст - де вона дивилась щойно. Це те саме, що у звіті, але живцем і в панелі.
function gazeMap(trail) {
  if (!trail.length) return '';
  const w = 150, h = 84, pad = 6;
  const toX = (yaw) => pad + (0.5 - Math.max(-1, Math.min(1, yaw / GAZE_SPAN)) / 2) * (w - 2 * pad);
  const toY = (pitch) => pad + (0.5 - Math.max(-1, Math.min(1, pitch / GAZE_SPAN)) / 2) * (h - 2 * pad);
  const dots = trail.slice(-GAZE_TRAIL).map((point, index, list) => {
    const weight = (index + 1) / list.length;
    const last = index === list.length - 1;
    return `<circle cx="${toX(point.yaw).toFixed(1)}" cy="${toY(point.pitch).toFixed(1)}"
      r="${last ? 4 : 1 + 2 * weight}" fill="${last ? '#34d399' : 'rgba(52,211,153,' + (0.12 + 0.5 * weight) + ')'}"/>`;
  }).join('');
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:${h}px;margin-top:8px;border-radius:7px;background:#0a0f1c">
    <rect x="${toX(SCREEN_HALF[0]).toFixed(1)}" y="${toY(SCREEN_HALF[1]).toFixed(1)}"
      width="${(toX(-SCREEN_HALF[0]) - toX(SCREEN_HALF[0])).toFixed(1)}"
      height="${(toY(-SCREEN_HALF[1]) - toY(SCREEN_HALF[1])).toFixed(1)}" rx="4"
      fill="rgba(59,130,246,.10)" stroke="#2d3d5e"/>
    <line x1="${w / 2}" y1="4" x2="${w / 2}" y2="${h - 4}" stroke="#1e2a44" stroke-dasharray="3 4"/>
    <line x1="4" y1="${h / 2}" x2="${w - 4}" y2="${h / 2}" stroke="#1e2a44" stroke-dasharray="3 4"/>
    ${dots}</svg>`;
}

class FaceInsightPanel {
  constructor(options = {}) {
    this.history = {};
    this.selfId = null;
    this.startedAt = null;
    this.frames = 0;
    this.host = document.createElement('div');
    this.host.id = 'faceinsight-panel-host';
    (options.root || document.body).appendChild(this.host);
    this.shadow = this.host.attachShadow({ mode: 'open' });
    this.shadow.innerHTML = `<style>@import url("${options.cssUrl || '/static/theme.css'}");</style>
      <div class="fi-panel" part="panel">
        <div class="fi-head">
          <span class="fi-logo"></span>
          <span class="fi-title">FaceInsight</span>
          <span class="fi-pill" data-el="pill">перевіряю…</span>
          <button class="fi-btn ghost" data-act="fold" title="згорнути">—</button>
        </div>
        <div class="fi-body">
          <div data-el="status" class="fi-note"></div>
          <button class="fi-btn primary wide" data-act="toggle">Почати аналіз</button>
          <div class="fi-turn" data-el="turn" hidden>
            <div class="fi-turn-title" data-el="turn-title">Для якісного 3D - 5 секунд</div>
            <div class="fi-note" data-el="turn-text">Повільно поверніть голову ліворуч, потім праворуч</div>
            <div class="fi-gauge"><i class="left" data-el="turn-left"></i><i class="right" data-el="turn-right"></i>
              <b data-el="turn-mark"></b></div>
            <button class="fi-btn ghost" data-act="turn-skip">пропустити</button>
          </div>
          <div class="fi-live" data-el="live" hidden></div>
          <div data-el="result" hidden></div>
          <div data-el="people"></div>
          <div data-el="topics-wrap" hidden>
            <div class="fi-section-title">Про що говорять</div>
            <div class="fi-chips" data-el="topics"></div>
            <div data-el="lines"></div>
          </div>
          <div class="fi-foot">
            <button class="fi-btn ghost" data-act="more">налаштування</button>
            <a class="fi-link" data-el="dash" target="_blank" href="#">панель сервісу \u2192</a>
          </div>
          <div data-el="more" hidden>
            <div class="fi-row" style="margin-bottom:8px">
              <span class="fi-note" style="flex:1">кого аналізувати</span>
              <select class="fi-select" data-act="mode">
                <option value="self">тільки я</option>
                <option value="all">усі учасники</option>
              </select>
            </div>
            <div class="fi-row" style="gap:6px">
              <button class="fi-btn" data-act="avatar" style="flex:1"
                title="окремий запис камери на 60 секунд - найкраща якість аватара">Запис 60 с для 3D</button>
              <button class="fi-btn ghost" data-act="diag">діагностика</button>
            </div>
            <div data-el="diag" hidden></div>
          </div>
        </div>
      </div>`;
    this.panel = this.shadow.querySelector('.fi-panel');
    this.el = (name) => this.shadow.querySelector(`[data-el="${name}"]`);
    this._bind();
    this._tick = setInterval(() => this._renderSession(), 1000);
  }

  _bind() {
    this.shadow.addEventListener('change', (event) => {
      if (event.target.dataset.act === 'mode' && this.onMode) this.onMode(event.target.value);
    });
    this.shadow.addEventListener('click', (event) => {
      const hit = event.target.closest('[data-act], [data-me], [data-rename]') || event.target;
      const act = hit.dataset.act;
      if (act === 'toggle' && this.onToggle) this.onToggle();
      if (act === 'fold') this.panel.classList.toggle('fi-folded');
      if (act === 'diag' && this.onDiagnostics) this.onDiagnostics();
      if (act === 'turn-skip') this.stopCalibration();
      if (act === 'more') {
        const box = this.el('more');
        box.hidden = !box.hidden;
        hit.textContent = box.hidden ? 'налаштування' : 'згорнути налаштування';
      }
      if (act === 'avatar' && this.onAvatar) this.onAvatar();
      if (act === 'speech' && this.onSpeech) this.onSpeech();
      if (act === 'record' && this.onRecord) this.onRecord();
      if (act === 'buildFromSession' && this.onBuildFromSession) { event.preventDefault(); this.onBuildFromSession(); }
      if (act === 'copy') {
        navigator.clipboard.writeText(this.lastDiagnostics || '').catch(() => {});
        event.target.textContent = 'скопійовано';
      }
      const me = hit.dataset.me;
      if (me) { this.selfId = me; if (this.onSelf) this.onSelf(me); this.renderPeople(); }
      const rename = hit.dataset.rename;
      if (rename) {
        const value = prompt('Імʼя учасника:', (this.history[rename] || {}).name || '');
        if (value && this.history[rename]) {
          this.history[rename].name = value;
          if (this.onRename) this.onRename(rename, value);
          this.renderPeople();
        }
      }
    });
    this._drag();
  }

  // Панель можна перетягнути: у Meet вона інакше перекриває плитки або елементи керування.
  _drag() {
    const head = this.shadow.querySelector('.fi-head');
    let origin = null;
    head.addEventListener('mousedown', (event) => {
      if (event.target.dataset.act) return;
      const box = this.panel.getBoundingClientRect();
      origin = { x: event.clientX, y: event.clientY, left: box.left, top: box.top };
      head.classList.add('fi-dragging');
    });
    window.addEventListener('mousemove', (event) => {
      if (!origin) return;
      this.panel.style.left = `${origin.left + event.clientX - origin.x}px`;
      this.panel.style.top = `${origin.top + event.clientY - origin.y}px`;
      this.panel.style.right = 'auto';
    });
    window.addEventListener('mouseup', () => {
      if (origin && this.onMove) this.onMove(this.panel.style.left, this.panel.style.top);
      origin = null;
      head.classList.remove('fi-dragging');
    });
  }

  setPosition(left, top) {
    if (!left || !top) return;
    Object.assign(this.panel.style, { left, top, right: 'auto' });
  }

  // Загальний стан сервісу: колір і текст у шапці.
  setHealth(kind, text) {
    const pill = this.el('pill');
    pill.className = `fi-pill ${kind}`;
    pill.textContent = text;
  }

  setStatus(text, warn) {
    this.el('status').innerHTML = (text ? `<div class="fi-note">${text}</div>` : '')
      + (warn ? `<div class="fi-warn">${warn}</div>` : '');
  }

  setRunning(running) {
    const button = this.shadow.querySelector('[data-act="toggle"]');
    button.textContent = running ? 'Зупинити' : 'Почати аналіз';
    button.className = `fi-btn ${running ? 'danger' : 'primary'}`;
    const mode = this.shadow.querySelector('[data-act="mode"]');
    if (mode) mode.disabled = running;
    this.startedAt = running ? Date.now() : null;
    if (!running) this.frames = 0;
    this._renderSession();
  }

  _renderSession() {
    const live = this.el('live');
    if (!live) return;
    live.hidden = !this.startedAt;
    if (!this.startedAt) return;
    const seconds = Math.floor((Date.now() - this.startedAt) / 1000);
    const clock = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
    const people = Object.keys(this.history).length;
    // Показуємо не перемикачі, а факт: що зараз справді працює. Сіра крапка - не працює.
    const dot = (on, text, title) =>
      `<span class="fi-dot ${on ? 'on' : ''}" title="${title}"><i></i>${text}</span>`;
    live.innerHTML = `<span class="fi-clock">${clock}</span>`
      + dot(true, `${people} ${people === 1 ? 'обличчя' : 'облич'}`, 'знайдено людей у кадрі')
      + dot(this.recording, `кадри ${this.recorded || 0}`, 'кадри для 3D-аватара')
      + dot(this.listening, this.chunks ? `мова ${this.chunks}` : 'мова', 'розпізнавання мови');
  }

  // --- поворот голови на старті ---
  startCalibration() {
    this.turn = { left: 0, right: 0, done: false, startedAt: Date.now() };
    this.el('turn').hidden = false;
    this.el('turn-title').textContent = 'Для якісного 3D - 5 секунд';
    this.el('turn-text').textContent = 'Повільно поверніть голову ліворуч, потім праворуч';
    this._paintTurn(0);
    clearTimeout(this._turnTimer);
    // не набридаємо: якщо за 45 с не вийшло, підказка зникає сама
    this._turnTimer = setTimeout(() => this.stopCalibration(), 45000);
  }

  stopCalibration() {
    clearTimeout(this._turnTimer);
    this.turn = null;
    const box = this.el('turn');
    if (box) box.hidden = true;
  }

  // Чий поворот рахувати: плитка «це я», а якщо її не позначили - єдина людина в аналізі.
  _isSelf(participantId) {
    if (this.selfId) return participantId === this.selfId;
    const faces = Object.keys(this.history).filter((id) => (this.history[id].last || {}).found);
    return faces.length <= 1;
  }

  _updateCalibration(participantId, result) {
    if (!this.turn || this.turn.done || !result.found || !result.head || !this._isSelf(participantId)) return;
    const yaw = Number(result.head.yaw) || 0;
    // дзеркало самопрегляду Meet міняє знак кута, але нам потрібні обидва боки - тож знак не важливий
    if (yaw < 0) this.turn.left = Math.max(this.turn.left, -yaw);
    else this.turn.right = Math.max(this.turn.right, yaw);
    this._paintTurn(yaw);
    if (this.turn.left >= 28 && this.turn.right >= 28) {
      this.turn.done = true;
      this.el('turn-title').textContent = 'Готово - обидва боки є';
      this.el('turn-text').textContent = 'Тепер просто розмовляйте, аналіз іде далі';
      clearTimeout(this._turnTimer);
      this._turnTimer = setTimeout(() => this.stopCalibration(), 4000);  // щоб «Готово» встигли побачити
    } else if (this.turn.left >= 28 || this.turn.right >= 28) {
      this.el('turn-text').textContent = 'Добре, тепер у другий бік';
    }
  }

  _paintTurn(yaw) {
    const share = (value) => `${Math.min(100, (100 * value) / 28).toFixed(0)}%`;
    this.el('turn-left').style.width = `calc(${share(this.turn.left)} * 0.5)`;
    this.el('turn-right').style.width = `calc(${share(this.turn.right)} * 0.5)`;
    const position = 50 + Math.max(-1, Math.min(1, yaw / (28 * 1.4))) * 50;
    this.el('turn-mark').style.left = `${position.toFixed(1)}%`;
  }

  pushFrame(participantId, name, result) {
    const entry = this.history[participantId] || (this.history[participantId] = { name, strip: [] });
    entry.name = name || entry.name;
    entry.last = result;
    entry.strip.push(result.found ? result.emotion : 'немає обличчя');
    if (entry.strip.length > 80) entry.strip.shift();
    entry.gaze = entry.gaze || [];
    if (result.gaze && typeof result.gaze.yaw === 'number') {
      // карта - відносно власного екрана людини (центр рахує сервіс), як і зона «в екран»
      const centre = result.gaze['центр'] || [0, 0];
      entry.gaze.push({ yaw: result.gaze.yaw - centre[0], pitch: result.gaze.pitch - centre[1] });
      if (entry.gaze.length > GAZE_TRAIL) entry.gaze.shift();
    }
    entry.screen = (entry.screen || 0) + (result.gaze && result.gaze.zone === 'екран' ? 1 : 0);
    entry.total = (entry.total || 0) + 1;
    this.frames += 1;
    this._updateCalibration(participantId, result);
    this.renderPeople();
    this._renderSession();
  }

  renderPeople() {
    const entries = Object.entries(this.history);
    if (!entries.length) {
      this.el('people').innerHTML = '<div class="fi-empty">облич ще не знайдено</div>';
      return;
    }
    this.el('people').innerHTML = entries.map(([id, entry]) => {
      const result = entry.last || {};
      const signals = result.signals || {};
      const gaze = result.gaze || {};
      const calibrating = signals['калібровано'] === false;
      // У профіль і без обличчя бари емоцій - це шум: AU рахуються по точках, яких не видно.
      // Чесніше сказати про це прямо, ніж показувати «страх 10%» на поверненій голові.
      const unreadable = result.emotion === 'профіль' ? 'обличчя у профіль - міміку не видно'
        : (result.found === false ? 'обличчя не видно' : '');
      const bars = Object.entries(result.emotions || {}).sort((a, b) => b[1] - a[1]).slice(0, 3)
        .map(([emotion, value]) => `<div class="fi-bar"><span>${emotion}</span>
          <i style="width:${Math.min(100, value * 250)}%;background:${EMOTION_COLORS[emotion] || '#64748b'}"></i>
          <b>${(value * 100).toFixed(0)}</b></div>`).join('');
      const strip = entry.strip.map((emotion) =>
        `<i style="background:${EMOTION_COLORS[emotion] || '#475569'}"></i>`).join('');
      const initial = (entry.name || '?').trim().charAt(0).toUpperCase();
      return `<div class="fi-card">
        <div class="fi-person-head">
          <span class="fi-ava">${initial}</span>
          <span class="fi-name" data-rename="${id}" title="натисніть, щоб виправити імʼя">${entry.name || id}</span>
          <button class="fi-btn ghost" data-me="${id}" title="позначити як мене">${this.selfId === id ? '★' : 'це я'}</button>
          <span class="fi-emotion" style="color:${EMOTION_COLORS[result.emotion] || '#94a3b8'}">${result.emotion || '—'}</span>
        </div>
        ${calibrating ? '<div class="fi-note">калібрування нейтралі…</div>'
          : (unreadable ? `<div class="fi-note">${unreadable}</div>` : bars)}
        <div class="fi-strip">${strip}</div>
        ${gazeMap(entry.gaze || [])}
        <div class="fi-meta">
          <span>дивиться <b>${ZONE_LABEL[gaze.zone] || '—'}</b></span>
          <span>в екран <b>${Math.round(100 * (entry.screen || 0) / Math.max(entry.total || 1, 1))}%</b></span>
          <span>голова <b>${result.head && result.head.yaw !== undefined ? result.head.yaw + '°' : '—'}</b></span>
          <span>${signals['говорить'] ? '<b>говорить</b>' : 'мовчить'}</span>
        </div>
      </div>`;
    }).join('');
  }

  renderTopics(topics, lines) {
    const wrap = this.el('topics-wrap');
    const hasData = (topics && topics.length) || (lines && lines.length);
    wrap.hidden = !hasData;
    if (!hasData) return;
    this.el('topics').innerHTML = (topics || [])
      .map((item) => `<span class="fi-chip">${item['слово']}<b>${item['разів']}</b></span>`).join('');
    this.el('lines').innerHTML = (lines || [])
      .map((line) => `<div class="fi-line"><b>${line.speaker || '?'}:</b> ${line.text}</div>`).join('');
  }

  // Плиток більше немає: setRecord/setSpeech лишаються, бо ними користуються й інші сторінки,
  // але тепер вони просто оновлюють рядок живого стану.
  setRecord(on, note, saved) {
    this.recording = on;
    this.recorded = saved === undefined ? (this.recorded || 0) : saved;
    this._renderSession();
    if (note) this.setStatus(note);
  }

  setSpeech(on, note, chunks) {
    this.listening = on;
    this.chunks = chunks === undefined ? (this.chunks || 0) : chunks;
    this._renderSession();
    if (note) this.setStatus(note);
  }

  // Коли від людини потрібна дія (дозволити мікрофон, натиснути іконку) - текст помилки нічого не
  // пояснює. Тому замість нього показуємо пронумеровані кроки, які видно одразу в панелі.
  setSteps(title, steps) {
    const box = this.el('status');
    if (!steps || !steps.length) return;
    box.innerHTML = `<div class="fi-steps"><div class="fi-steps-title">${title}</div>`
      + steps.map((text, index) => `<div class="fi-step"><i>${index + 1}</i><span>${text}</span></div>`).join('')
      + '</div>';
  }

  // Підсумок після зупинки: куди йти далі, без копання в логах.
  setResult(links) {
    const box = this.el('result');
    box.hidden = !links || !links.length;
    if (box.hidden) return;
    box.innerHTML = '<div class="fi-result">'
      + links.map((item) => `<a class="fi-result-row" target="_blank" href="${item.href || '#'}"
          ${item.act ? `data-act="${item.act}"` : ''}><span>${item.label}</span>
          <b>${item.hint || ''}</b></a>`).join('')
      + '</div>';
  }

  showDiagnostics(text) {
    this.lastDiagnostics = text;
    const box = this.el('diag');
    box.hidden = !box.hidden;
    box.innerHTML = box.hidden ? ''
      : `<div class="fi-pre">${text}</div><button class="fi-btn ghost" data-act="copy">скопіювати</button>`;
  }
}

if (typeof window !== 'undefined') window.FaceInsightPanel = FaceInsightPanel;
