// Нарізання звукового потоку на шматки для розпізнавання. Спільний код для offscreen-сторінки
// розширення і для сторінки живого аналізу.
//
// Сирий PCM, а не MediaRecorder: при нарізанні MediaRecorder заголовок контейнера є лише в першому
// шматку, і решта окремо не декодуються. AudioContext одразу на 16 кГц дає те, що треба whisper.

class AudioPump {
  constructor({ stream, kind = 'tab', seconds = 15, rate = 16000, audible = false, onChunk }) {
    this.kind = kind;
    this.rate = rate;
    this.seconds = seconds;
    this.onChunk = onChunk;
    this.stream = stream;
    this.startedAt = Date.now();
    this.context = new AudioContext({ sampleRate: rate });
    const input = this.context.createMediaStreamSource(stream);
    if (audible) input.connect(this.context.destination);  // звук вкладки повертаємо користувачу
    this.processor = this.context.createScriptProcessor(4096, 1, 1);
    const mute = this.context.createGain();
    mute.gain.value = 0;  // гілка аналізу звучати не повинна
    input.connect(this.processor);
    this.processor.connect(mute);
    mute.connect(this.context.destination);

    this.chunk = [];
    this.samples = 0;
    this.processor.onaudioprocess = (event) => this._collect(event.inputBuffer.getChannelData(0));
    // Без жесту користувача AudioContext стартує у стані suspended, і onaudioprocess не викликається
    // жодного разу - саме тому запис мови «працював», але не давав нічого.
    this.ready = this.context.resume().then(() => this.context.state).catch((error) => 'error: ' + error.message);
    this.chunks = 0;
  }

  _collect(data) {
    let level = 0;
    for (let i = 0; i < data.length; i += 1) level = Math.max(level, Math.abs(data[i]));
    this.loudest = Math.max(this.loudest || 0, level);  // для діагностики: чи взагалі доходить звук
    this.blocks = (this.blocks || 0) + 1;
    this.chunk.push(new Float32Array(data));
    this.samples += data.length;
    if (this.samples < this.rate * this.seconds) return;
    const merged = new Float32Array(this.samples);
    let position = 0;
    for (const part of this.chunk) { merged.set(part, position); position += part.length; }
    // Абсолютний час початку шматка (секунди епохи). Кадри пишуться в абсолютному часі, і лише так
    // репліку можна зіставити з тим, чиї губи в цю мить рухались. Відносний зсув від старту запису
    // не перетинався з жодним кадром - і всі репліки підписувались «хтось».
    const offset = Date.now() / 1000 - this.seconds;
    this.chunk = [];
    this.samples = 0;
    // тиша не варта розпізнавання: це і час, і сміттєві репліки на кшталт «дякую за перегляд»
    let peak = 0;
    for (let i = 0; i < merged.length; i += 1) peak = Math.max(peak, Math.abs(merged[i]));
    if (peak >= 0.012) {
      this.chunks += 1;
      this.onChunk(AudioPump.encodeWav(merged, this.rate), this.kind, offset);
    }
  }

  stop() {
    this.processor.disconnect();
    this.stream.getTracks().forEach((track) => track.stop());
    this.context.close();
  }

  static encodeWav(samples, rate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const write = (offset, text) => [...text].forEach((ch, i) => view.setUint8(offset + i, ch.charCodeAt(0)));
    write(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); write(8, 'WAVEfmt ');
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    write(36, 'data'); view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i += 1) {
      const value = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }
}

if (typeof window !== 'undefined') window.AudioPump = AudioPump;
