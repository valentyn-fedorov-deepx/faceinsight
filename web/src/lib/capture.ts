// Живе захоплення у вікні програми: камера або вікно дзвінка (+ звук) -> сервіс по WebSocket.
//
// Кадри: 4 на секунду, JPEG; наступний іде лише після відповіді на попередній, тож затримка не
// накопичується, навіть коли аналіз повільніший. Звук: 16 кГц моно, ріжемо на фрази за паузами
// (інакше слова рвуться на межі шматків), але не довше 12 с.

export interface LiveFace {
  key: string
  number: number
  name: string
  found: boolean
  rect: [number, number, number, number]
  zone: string | null
  emotion: string | null
  reasons: string[]
  speaking: boolean
  calibrated: boolean
  attention: number
  talk: number
}

const FRAME = 1, AUDIO = 2
const FPS = 4
// поріг мови (RMS): у мікрофона є шум кімнати, а звук дзвінка - цифровий, тиша в ньому майже нуль
const VOICE_LEVEL = [0.012, 0.002]

function header(type: number, kind: number, ts: number): ArrayBuffer {
  const buffer = new ArrayBuffer(12)
  const view = new DataView(buffer)
  view.setUint8(0, type)
  view.setUint8(1, kind)
  view.setFloat64(4, ts, true)
  return buffer
}

class AudioChunker {
  private parts: Float32Array[] = []
  private samples = 0
  private startedAt = 0
  private quietMs = 0
  private voiced = false
  private context: AudioContext
  private node: AudioWorkletNode | null = null
  private source: MediaStreamAudioSourceNode | null = null
  level = 0

  private stream: MediaStream
  private kind: number
  private send: (data: ArrayBuffer) => void

  constructor(stream: MediaStream, kind: number, send: (data: ArrayBuffer) => void) {
    this.stream = stream
    this.kind = kind
    this.send = send
    this.context = new AudioContext({ sampleRate: 16000 })
  }

  async start() {
    await this.context.audioWorklet.addModule('/pcm-worklet.js')
    this.source = this.context.createMediaStreamSource(this.stream)
    this.node = new AudioWorkletNode(this.context, 'pcm-capture')
    this.node.port.onmessage = (event) => this.push(event.data as Float32Array)
    this.source.connect(this.node)
    // вузол має бути під'єднаний до виходу, інакше Chrome його не крутить; тиша, бо ми нічого не пишемо в out
    const mute = this.context.createGain()
    mute.gain.value = 0
    this.node.connect(mute).connect(this.context.destination)
  }

  private push(block: Float32Array) {
    if (!this.samples) this.startedAt = Date.now() / 1000 - block.length / 16000
    this.parts.push(block)
    this.samples += block.length
    let energy = 0
    for (let i = 0; i < block.length; i += 4) energy += block[i] * block[i]
    const rms = Math.sqrt(energy / (block.length / 4))
    this.level = Math.min(1, rms * 12)
    const blockMs = (block.length / 16000) * 1000
    if (rms > VOICE_LEVEL[this.kind]) { this.voiced = true; this.quietMs = 0 } else { this.quietMs += blockMs }
    const seconds = this.samples / 16000
    if ((this.voiced && this.quietMs >= 600 && seconds >= 2) || seconds >= 12) this.flush()
    else if (!this.voiced && seconds >= 6) this.reset()  // лише тиша - не шлемо
  }

  private reset() { this.parts = []; this.samples = 0; this.voiced = false; this.quietMs = 0 }

  flush() {
    if (this.voiced && this.samples > 8000) {
      const pcm = new Int16Array(this.samples)
      let offset = 0
      for (const part of this.parts) {
        for (let i = 0; i < part.length; i++) pcm[offset++] = Math.max(-1, Math.min(1, part[i])) * 32767
      }
      const head = new Uint8Array(header(AUDIO, this.kind, this.startedAt))
      const message = new Uint8Array(head.length + pcm.byteLength)
      message.set(head, 0)
      message.set(new Uint8Array(pcm.buffer), head.length)
      this.send(message.buffer)
    }
    this.reset()
  }

  async stop() {
    this.flush()
    this.source?.disconnect()
    this.node?.disconnect()
    await this.context.close().catch(() => {})
  }
}

export class LiveCapture {
  video: HTMLVideoElement
  private stream: MediaStream | null = null
  private mic: MediaStream | null = null
  private socket: WebSocket | null = null
  private timer = 0
  private inFlight = false
  private sent = 0
  private canvas = document.createElement('canvas')
  private chunkers: AudioChunker[] = []
  onFaces: (faces: LiveFace[]) => void = () => {}
  onEnded: () => void = () => {}
  micOn = false
  systemAudio = false

  constructor(video: HTMLVideoElement) {
    this.video = video
  }

  /** Відкрити джерело (тут браузер питає дозвіл). Повертає, чи є звук. */
  async open(kind: 'camera' | 'screen') {
    if (kind === 'camera') {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      })
    } else {
      // звук дзвінка - чистий цифровий сигнал: ехо- і шумодав тут лише ріжуть мову; підсилення лишаємо
      // (тиха вкладка інакше губиться як тиша). Свою вкладку обирати не даємо - вийшло б дзеркало.
      this.stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 10 }, width: { max: 1920 }, height: { max: 1080 } },
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true },
        selfBrowserSurface: 'exclude',
        surfaceSwitching: 'include',
        systemAudio: 'include',
      } as DisplayMediaStreamOptions)
      this.systemAudio = this.stream.getAudioTracks().length > 0
    }
    // мікрофон окремим запитом: його відсутність не має блокувати аналіз облич
    try {
      this.mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } })
      this.micOn = true
    } catch {
      this.micOn = false
    }
    this.stream.getVideoTracks()[0].addEventListener('ended', () => this.onEnded())
    this.video.srcObject = new MediaStream(this.stream.getVideoTracks())
    this.video.muted = true
    await this.video.play()
  }

  async start(wsPath: string) {
    const url = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${wsPath}`
    this.socket = new WebSocket(url)
    this.socket.binaryType = 'arraybuffer'
    await new Promise<void>((resolve, reject) => {
      this.socket!.onopen = () => resolve()
      this.socket!.onerror = () => reject(new Error('сервіс не прийняв з\'єднання'))
    })
    this.socket.onmessage = (event) => {
      this.inFlight = false
      try {
        const data = JSON.parse(event.data as string)
        if (data.type === 'frame') this.onFaces(data.faces as LiveFace[])
      } catch { /* службове */ }
    }
    const send = (data: ArrayBuffer) => { if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(data) }
    // мікрофон - сама людина за комп'ютером; звук вікна - інші учасники дзвінка
    if (this.mic) this.chunkers.push(new AudioChunker(new MediaStream(this.mic.getAudioTracks()), 0, send))
    if (this.systemAudio && this.stream) this.chunkers.push(new AudioChunker(new MediaStream(this.stream.getAudioTracks()), 1, send))
    for (const chunker of this.chunkers) await chunker.start().catch(() => {})
    this.timer = window.setInterval(() => this.sendFrame(), 1000 / FPS)
  }

  get audioLevel(): number {
    return Math.max(0, ...this.chunkers.map((c) => c.level))
  }

  setMic(on: boolean) {
    this.mic?.getAudioTracks().forEach((track) => { track.enabled = on })
    this.micOn = on
  }

  private sendFrame() {
    if (this.inFlight || !this.socket || this.socket.readyState !== WebSocket.OPEN) return
    const { videoWidth: w, videoHeight: h } = this.video
    if (!w || !h) return
    const scale = Math.min(1, 1920 / w)
    this.canvas.width = Math.round(w * scale)
    this.canvas.height = Math.round(h * scale)
    this.canvas.getContext('2d')!.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height)
    this.inFlight = true
    const ts = Date.now() / 1000
    this.canvas.toBlob(async (blob) => {
      if (!blob || !this.socket || this.socket.readyState !== WebSocket.OPEN) { this.inFlight = false; return }
      const head = new Uint8Array(header(FRAME, 0, ts))
      const body = new Uint8Array(await blob.arrayBuffer())
      const message = new Uint8Array(head.length + body.length)
      message.set(head, 0)
      message.set(body, head.length)
      this.socket.send(message.buffer)
      const number = ++this.sent
      // відповідь загубилась - не зависаємо (але не відпускаємо вже наступний кадр)
      window.setTimeout(() => { if (this.sent === number) this.inFlight = false }, 3000)
    }, 'image/jpeg', 0.82)
  }

  async stop() {
    window.clearInterval(this.timer)
    for (const chunker of this.chunkers) await chunker.stop()
    this.chunkers = []
    await new Promise((resolve) => setTimeout(resolve, 300))  // останній шматок звуку встигає піти
    this.socket?.close()
    this.stream?.getTracks().forEach((track) => track.stop())
    this.mic?.getTracks().forEach((track) => track.stop())
    this.video.srcObject = null
  }
}
