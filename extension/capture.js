// Пошук відеоплиток учасників і знімання кадрів. Нічого не надсилає сам - віддає кадр через sendFrame,
// щоб той самий код працював і в розширенні (через service worker), і на тестовій сторінці (fetch напряму).

class FaceInsightCapture {
  constructor({ fps = 5, size = 320, sendFrame, onTiles }) {
    this.intervalMs = Math.round(1000 / fps);
    this.size = size;
    this.sendFrame = sendFrame;
    this.onTiles = onTiles || (() => {});
    this.canvas = document.createElement('canvas');
    this.context = this.canvas.getContext('2d', { willReadFrequently: true });
    this.timer = null;
    this.busy = false;
  }

  // Плитка учасника: відео з ненульовим розміром + найближче ім'я з DOM.
  findTiles() {
    const tiles = [];
    for (const video of document.querySelectorAll('video')) {
      if (!video.videoWidth || !video.videoHeight || video.paused) continue;
      const rect = video.getBoundingClientRect();
      if (rect.width < 80 || rect.height < 60) continue;
      tiles.push({ video, id: this.participantId(video), name: this.participantName(video) });
    }
    return tiles;
  }

  participantId(video) {
    const holder = video.closest('[data-participant-id]');
    if (holder) return holder.getAttribute('data-participant-id');
    const requested = video.closest('[data-requested-participant-id]');
    if (requested) return requested.getAttribute('data-requested-participant-id');
    return video.dataset.faceinsightId || (video.dataset.faceinsightId = 'tile-' + Math.random().toString(36).slice(2, 8));
  }

  // Ім'я учасника Meet не має свого атрибута, тому шукаємо текст у плитці й відкидаємо підписи кнопок.
  // Перший варіант цієї евристики на реальній зустрічі дав «Кадрувати» - назву кнопки, тож тепер
  // виключаємо все, що лежить у кнопках, приховане для доступності або схоже на елемент керування,
  // а серед решти беремо напис, найближчий до низу плитки (Meet друкує ім'я внизу ліворуч).
  participantName(video) {
    const manual = FaceInsightCapture.manualNames[this.participantId(video)];
    if (manual) return manual;
    const tile = video.closest('[data-participant-id]') || video.parentElement?.parentElement || video.parentElement;
    if (!tile) return 'учасник';
    const box = tile.getBoundingClientRect();
    const candidates = [];
    for (const element of tile.querySelectorAll('div, span')) {
      if (element.childElementCount) continue;
      const text = (element.textContent || '').trim();
      if (text.length < 2 || text.length > 40) continue;
      if (/^\d+$/.test(text) || text.includes('/')) continue;
      if (FaceInsightCapture.UI_WORDS.test(text)) continue;
      if (element.closest('button, [role="button"], [role="menu"], [aria-hidden="true"]')) continue;
      const rect = element.getBoundingClientRect();
      if (!rect.width || !rect.height) continue;
      candidates.push({ text, bottom: rect.bottom - box.top });
    }
    if (!candidates.length) return 'учасник';
    candidates.sort((a, b) => b.bottom - a.bottom);
    return candidates[0].text;
  }

  grab(video) {
    const scale = this.size / Math.max(video.videoWidth, video.videoHeight);
    this.canvas.width = Math.round(video.videoWidth * scale);
    this.canvas.height = Math.round(video.videoHeight * scale);
    this.context.drawImage(video, 0, 0, this.canvas.width, this.canvas.height);
    return this.canvas.toDataURL('image/jpeg', 0.7);
  }

  async tick() {
    if (this.busy) return;
    this.busy = true;
    try {
      const tiles = this.findTiles();
      this.onTiles(tiles);
      for (const tile of tiles) {
        let image;
        try {
          image = this.grab(tile.video);
        } catch (error) {
          continue; // кадр ще не готовий або захищений
        }
        await this.sendFrame({ participant_id: tile.id, name: tile.name, ts: Date.now(), image });
      }
    } finally {
      this.busy = false;
    }
  }

  start() {
    if (this.timer) return;
    this.timer = setInterval(() => this.tick(), this.intervalMs);
  }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
  }
}

// Підписи кнопок інтерфейсу Meet, які не можуть бути іменем людини (укр. і англ. версії).
FaceInsightCapture.UI_WORDS = new RegExp([
  'кадрувати', 'закріпити', 'відкріпити', 'вимкнути', 'увімкнути', 'більше', 'мікрофон', 'камер',
  'презентац', 'прибрати', 'показати', 'приглушити', 'учасник', 'чат', 'субтитр', 'вийти',
  'pin', 'unpin', 'frame', 'fit', 'mute', 'more options', 'present', 'remove', 'you$', 'ви$',
].join('|'), 'i');

// Ручні імена: якщо евристика промахнулась, користувач перейменовує плитку в панелі, і це тут.
FaceInsightCapture.manualNames = {};

if (typeof window !== 'undefined') window.FaceInsightCapture = FaceInsightCapture;
