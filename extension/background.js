// Службовий воркер: єдина точка, яка ходить до локального сервісу. Контент-скрипт сам нікуди не стукає,
// тож сторінка Meet не бачить ні адреси сервісу, ні кадрів.

const DEFAULT_SERVER = 'http://127.0.0.1:8750';
let state = { sessionId: null, server: DEFAULT_SERVER };

chrome.storage.local.get(['server', 'sessionId']).then((saved) => {
  state.server = saved.server || DEFAULT_SERVER;
  state.sessionId = saved.sessionId || null;
});

async function call(path, payload) {
  const options = payload
    ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    : {};
  const response = await fetch(state.server + path, options);
  if (!response.ok) {
    // сервіс пояснює причину в тілі відповіді - без цього користувач бачив лише «HTTP 400»
    let detail = '';
    try {
      const body = await response.json();
      detail = body && body.error ? ': ' + body.error : '';
    } catch (error) {
      detail = '';
    }
    throw new Error(`HTTP ${response.status}${detail}`);
  }
  return response.json();
}

const handlers = {
  async health() {
    const data = await call('/health');
    return data && data.error ? data : { ...data, server: state.server };
  },
  async 'session.start'(message) {
    const data = await call('/api/session/start', {
      meet_id: message.meetId || '', title: message.title || '',
      consent_mode: message.consentMode || 'self', participants: message.participants || [],
    });
    state.sessionId = data.session_id;
    await chrome.storage.local.set({ sessionId: state.sessionId });
    return data;
  },
  async 'session.stop'() {
    if (!state.sessionId) return { ok: true };
    const data = await call('/api/session/stop', { session_id: state.sessionId });
    const url = state.server + data.report;
    state.sessionId = null;
    await chrome.storage.local.set({ sessionId: null });
    return { ...data, reportUrl: url };
  },
  async frame(message) {
    if (!state.sessionId) return { skipped: true };
    return call('/api/frame', { session_id: state.sessionId, ...message.payload });
  },
  async caption(message) {
    if (!state.sessionId) return { skipped: true };
    return call('/api/caption', { session_id: state.sessionId, ...message.payload });
  },
  async live() {
    if (!state.sessionId) return { error: 'сесія не запущена' };
    return call('/api/live?session_id=' + state.sessionId);
  },
  async participant(message) {
    if (!state.sessionId) return { skipped: true };
    return call('/api/participant', { session_id: state.sessionId, ...message.payload });
  },
  // Захоплення звуку: сам воркер не вміє працювати з аудіо, тому піднімаємо offscreen-сторінку
  async 'audio.start'(message, sender) {
    const tabId = (message && message.tabId) || (sender && sender.tab && sender.tab.id);
    if (!tabId) return { error: 'немає вкладки для захоплення' };
    // Звук вкладки й мікрофон - незалежні джерела. Якщо вкладку захопити не вдалось (Chrome вимагає
    // кліку по іконці розширення), це не привід лишати людину взагалі без розпізнавання:
    // власний мікрофон такого дозволу не потребує, тож продовжуємо з тим, що є.
    // Порядок важливий: Chrome відмовляє з "Cannot capture a tab with an active stream", поки на
    // вкладці висить попередній потік. Тому спершу прибираємо старий захват, і лише потім просимо новий -
    // інакше перша ж спроба назавжди лишає користувача з цією помилкою.
    await handlers['audio.stop']();
    let streamId = null;
    let tabProblem = '';
    try {
      streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });
    } catch (error) {
      const text = String(error.message || error);
      tabProblem = /active stream/i.test(text)
        ? 'на цій вкладці вже є активний захват - оновіть вкладку (F5)'
        : (/invoked|activeTab|permission/i.test(text)
          ? 'щоб чути інших учасників, натисніть іконку FaceInsight у панелі інструментів Chrome'
          : 'звук вкладки недоступний: ' + text);
    }
    try {
      await chrome.offscreen.createDocument({
        url: chrome.runtime.getURL('offscreen.html'), reasons: ['USER_MEDIA'],
        justification: 'захоплення звуку зустрічі для локального розпізнавання',
      });
    } catch (error) {
      if (!/already/i.test(String(error.message || error))) {
        return { 'помилки': ['не вдалося підняти сторінку захоплення: ' + (error.message || error)] };
      }
    }
    const result = await chrome.runtime.sendMessage({
      target: 'offscreen', type: 'audio.start', streamId, server: state.server,
      sessionId: state.sessionId, withMic: message.withMic !== false, selfId: message.selfId || '',
    });
    if (tabProblem) (result['помилки'] = result['помилки'] || []).push(tabProblem);
    // мікрофон для origin розширення треба дозволити один раз на окремій сторінці:
    // в offscreen-документі Chrome не має де показати запит дозволу
    const micDenied = !message.quiet
      && (result['помилки'] || []).some((text) => /Permission|NotAllowed|dismissed/i.test(text));
    if (micDenied) {
      await chrome.tabs.create({ url: chrome.runtime.getURL('mic.html') });
      result['помилки'].push('відкрив сторінку дозволу мікрофона - натисніть «Дозволити» і спробуйте ще раз');
    }
    return result;
  },
  async 'audio.stop'() {
    const existing = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
    if (!existing.length) return { ok: true };
    try {
      await chrome.runtime.sendMessage({ target: 'offscreen', type: 'audio.stop' });
    } catch (error) {
      // сторінка могла вже вмерти - все одно закриваємо
    }
    try {
      await chrome.offscreen.closeDocument();
    } catch (error) {
      // вже закрита
    }
    return { ok: true };
  },
  // Шматок звуку з контент-скрипта. Відправляє його саме воркер: fetch зі сторінки Meet упирався б
  // у її CSP, а у воркера своя політика й наш host_permissions на 127.0.0.1.
  async 'audio.chunk'(message) {
    const binary = atob(message.wav);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    const response = await fetch(state.server + '/api/audio', {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav', 'X-Session-Id': state.sessionId || '',
                 'X-Source': message.kind || 'mic', 'X-Offset': String(message.offset || 0),
                 'X-Speaker': encodeURIComponent(message.speaker || '') },
      body: bytes,
    });
    return response.ok ? { ok: true } : { error: 'сервіс не прийняв звук: ' + response.status };
  },
  async log(message) {
    return call('/api/log', { text: message.text, session_id: state.sessionId || message.session || '' });
  },
  // стан збірки, щоб панель показувала етап, а не просто «запущено»
  async 'avatar.state'(message) {
    const data = await call('/api/avatar/jobs');
    if (data.error) return data;
    const job = (data.jobs || {})[message.jobId] || {};
    return { 'стан': job['стан'] || null, url: `${state.server}/avatar/${message.jobId}` };
  },
  async 'avatar.fromSession'(message) {
    const data = await call('/api/avatar/from_session',
      { session_id: message.sessionId, participant_id: message.participantId });
    return { ...data, avatarUrl: data['завдання'] ? `${state.server}/avatar/${data['завдання']}` : null };
  },
  async 'audio.state'() {
    const existing = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
    if (!existing.length) return { active: false };
    try {
      return { active: true, ...(await chrome.runtime.sendMessage({ target: 'offscreen', type: 'audio.state' })) };
    } catch (error) {
      return { active: false, error: String(error.message || error) };
    }
  },
  async openRecorder() {
    const url = chrome.runtime.getURL('recorder.html')
      + `?server=${encodeURIComponent(state.server)}&session=${encodeURIComponent(state.sessionId || 'manual')}`;
    await chrome.tabs.create({ url });
    return { ok: true };
  },
  async openReport(message) {
    if (message.url) await chrome.tabs.create({ url: message.url });
    return { ok: true };
  },
};

// Клік по іконці розширення = дозвіл на захоплення цієї вкладки. Одразу і вмикаємо запис мови,
// щоб користувачу не доводилось робити два кроки.
chrome.action.onClicked.addListener(async (tab) => {
  if (!tab || !tab.id || !/^https:\/\/meet\.google\.com\//.test(tab.url || '')) return;
  const result = await handlers['audio.start']({ withMic: true, tabId: tab.id }, { tab });
  chrome.tabs.sendMessage(tab.id, { type: 'audio.started', result }).catch(() => {});
});

// Та сама дія з клавіатури (Alt+Shift+M): натискання гарячої клавіші Chrome теж вважає жестом
// користувача й відкриває доступ до звуку вкладки - це швидше, ніж шукати іконку в панелі.
chrome.commands.onCommand.addListener(async (command, tab) => {
  if (command !== 'toggle-audio' || !tab) return;
  const contexts = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  if (contexts.length) {
    await handlers['audio.stop']();
    chrome.tabs.sendMessage(tab.id, { type: 'audio.started', result: { 'зупинено': true } }).catch(() => {});
    return;
  }
  const result = await handlers['audio.start']({ withMic: true, tabId: tab.id }, { tab });
  chrome.tabs.sendMessage(tab.id, { type: 'audio.started', result }).catch(() => {});
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  const handler = handlers[message.type];
  if (!handler) {
    sendResponse({ error: 'невідомий запит ' + message.type });
    return false;
  }
  handler(message, sender)
    .then((data) => sendResponse(data))
    .catch((error) => sendResponse({ error: String(error.message || error) }));
  return true; // відповідь асинхронна
});
