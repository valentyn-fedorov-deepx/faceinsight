import { useCallback, useEffect, useRef, useState } from 'react'
import { AppWindow, ArrowLeft, Mic, MicOff, Square, Video } from 'lucide-react'
import { api } from '../lib/api'
import { LiveCapture, type LiveFace } from '../lib/capture'
import { clock, EMOTION_COLORS, personColor, ZONE_TEXT } from '../lib/format'
import { go, toast, useServiceEvents } from '../lib/store'

type Phase = 'intro' | 'starting' | 'running' | 'stopping' | 'error'

interface Caption { id?: number; ts: number; speaker: string; text: string }

function zoneClass(face: LiveFace) {
  if (!face.found) return 'lost'
  if (face.zone === 'екран' || !face.zone) return ''
  if (face.zone === 'вниз') return 'down'
  if (face.zone === 'вгору') return 'up'
  return 'away'
}

export default function Live({ source }: { source: 'camera' | 'screen' }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const capture = useRef<LiveCapture | null>(null)
  const sessionRef = useRef<string | null>(null)
  const [phase, setPhase] = useState<Phase>(source === 'camera' ? 'starting' : 'intro')
  const [error, setError] = useState('')
  const [faces, setFaces] = useState<LiveFace[]>([])
  const [captions, setCaptions] = useState<Caption[]>([])
  const [started, setStarted] = useState(0)
  const [now, setNow] = useState(Date.now())
  const [mic, setMic] = useState(false)
  const [system, setSystem] = useState(false)
  const [level, setLevel] = useState(0)
  const [size, setSize] = useState({ w: 0, h: 0 })

  const begin = useCallback(async () => {
    setPhase('starting')
    setError('')
    const video = videoRef.current!
    const live = new LiveCapture(video)
    capture.current = live
    try {
      await live.open(source)
    } catch (err) {
      const name = (err as DOMException).name
      setError(name === 'NotAllowedError'
        ? (source === 'camera' ? 'Доступ до камери заборонено. Дозвольте камеру для цієї сторінки (значок у рядку адреси) і спробуйте ще раз.'
          : 'Вибір вікна скасовано.')
        : name === 'NotReadableError' ? 'Камера зайнята іншою програмою. Закрийте її або оберіть «Вікно дзвінка».'
        : name === 'NotFoundError' ? 'Камеру не знайдено. Під\'єднайте її або проаналізуйте вікно дзвінка чи відеофайл.'
        : `Не вдалося відкрити джерело: ${(err as Error).message}`)
      setPhase(source === 'camera' ? 'error' : 'intro')
      return
    }
    try {
      const session = await api.create(source)
      sessionRef.current = session.id
      live.onFaces = setFaces
      live.onEnded = () => finish()
      await live.start(session.ws)
      setMic(live.micOn)
      setSystem(live.systemAudio)
      setStarted(Date.now())
      setPhase('running')
    } catch (err) {
      await live.stop()
      setError(`Сервіс не прийняв сесію: ${(err as Error).message}`)
      setPhase('error')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source])

  const finish = useCallback(async () => {
    if (!capture.current) return
    setPhase('stopping')
    const live = capture.current
    capture.current = null
    await live.stop()
    const id = sessionRef.current
    if (id) {
      await api.stop(id).catch(() => {})
      go(`/s/${id}`)
    } else {
      go('/')
    }
  }, [])

  useEffect(() => {
    if (source === 'camera') begin()
    return () => {
      // пішли зі сторінки посеред запису - сесію все одно закриваємо, щоб звіт зібрався
      const live = capture.current
      if (live) {
        capture.current = null
        live.stop().then(() => { if (sessionRef.current) api.stop(sessionRef.current).catch(() => {}) })
      }
    }
  }, [source, begin])

  useEffect(() => {
    if (phase !== 'running') return
    const timer = window.setInterval(() => {
      setNow(Date.now())
      setLevel(capture.current?.audioLevel ?? 0)
      const v = videoRef.current
      if (v) setSize({ w: v.clientWidth, h: v.clientHeight })
    }, 250)
    return () => window.clearInterval(timer)
  }, [phase])

  useServiceEvents((event) => {
    if (event.type === 'caption' && event.session === sessionRef.current) {
      const next = { id: event.id as number | undefined, ts: event.ts as number, speaker: event.speaker as string, text: event.text as string }
      // та сама репліка з уточненим мовцем (луну з мікрофона віддали звуку дзвінка) - замінюємо, а не дублюємо
      setCaptions((list) => (next.id !== undefined && list.some((c) => c.id === next.id)
        ? list.map((c) => (c.id === next.id ? next : c))
        : [...list.slice(-40), next]))
    }
    if (event.type === 'warning' && event.session === sessionRef.current) toast(String(event.message), true)
  }, [])

  const toggleMic = () => {
    const next = !mic
    capture.current?.setMic(next)
    setMic(next)
  }

  const visible = faces.filter((face) => face.found)
  const SourceIcon = source === 'camera' ? Video : AppWindow

  return (
    <div className="live-page">
      <header className="live-head">
        <button className="icon-btn" onClick={() => (phase === 'running' ? finish() : go('/'))} title="Назад">
          <ArrowLeft size={18} />
        </button>
        <SourceIcon size={18} className="faint" />
        <span className="title">{source === 'camera' ? 'Камера' : 'Вікно дзвінка'}</span>
        {phase === 'running' && <span className="chip live"><span className="dot" />запис · {clock((now - started) / 1000)}</span>}
        <span style={{ flex: 1 }} />
        {phase === 'running' && (
          <>
            {system && <span className="chip" title="Звук дзвінка теж розпізнається">звук дзвінка</span>}
            <button className={`btn sm ${mic ? '' : 'ghost'}`} onClick={toggleMic} title={mic ? 'Вимкнути мікрофон' : 'Увімкнути мікрофон'}>
              {mic ? <Mic size={15} /> : <MicOff size={15} />}
              {mic ? 'мікрофон' : 'без мікрофона'}
              {mic && <i style={{ display: 'inline-block', width: 26, height: 4, borderRadius: 4, background: 'var(--bg-raised)', overflow: 'hidden' }}>
                <i style={{ display: 'block', height: '100%', width: `${Math.round(level * 100)}%`, background: 'var(--ok)' }} /></i>}
            </button>
            <button className="btn primary" onClick={finish}><Square size={14} fill="currentColor" />Завершити</button>
          </>
        )}
        {phase === 'stopping' && <span className="row muted"><span className="spinner" />збираю звіт…</span>}
      </header>

      <div className="live-stage">
        {(phase === 'intro' || phase === 'error') && (
          <div className="start-panel">
            <span className="big-icon">{source === 'camera' ? <Video size={34} /> : <AppWindow size={34} />}</span>
            <h1>{source === 'camera' ? 'Камера' : 'Оберіть вікно дзвінка'}</h1>
            {source === 'screen' && (
              <p className="muted">Відкриється стандартний вибір Windows: вкладка з Meet, вікно Zoom чи Teams або весь екран.
                Щоб розпізнавати й голоси інших, позначте <b>«Поділитися звуком»</b>. Ваш мікрофон підхопиться сам.</p>
            )}
            {error && <div className="notice warn" style={{ textAlign: 'left' }}>{error}</div>}
            <button className="btn primary lg" onClick={begin}>{source === 'camera' ? 'Спробувати ще раз' : 'Обрати вікно'}</button>
            <p className="faint small">Інші учасники мають знати, що дзвінок аналізується. Відео нікуди не відправляється.</p>
          </div>
        )}
        {phase === 'starting' && <div className="row muted"><span className="spinner" />відкриваю джерело…</div>}
        <div className="live-video" style={{ display: phase === 'running' || phase === 'stopping' ? 'block' : 'none' }}>
          <video ref={videoRef} playsInline muted />
          {size.w > 0 && faces.map((face) => {
            const [x0, y0, x1, y1] = face.rect
            const left = x0 * size.w, top = y0 * size.h
            return (
              <div key={face.key} className={`face-box ${zoneClass(face)}`}
                   style={{ left, top, width: (x1 - x0) * size.w, height: (y1 - y0) * size.h }}>
                <span className="face-label">
                  <span className="avatar-dot" style={{ width: 16, height: 16, fontSize: 10, background: personColor(face.number - 1) }}>{face.number}</span>
                  {face.found ? (ZONE_TEXT[face.zone ?? ''] ?? '—') : 'не видно'}
                  {face.speaking && <span className="talk">· говорить</span>}
                </span>
              </div>
            )
          })}
        </div>
      </div>

      <aside className="live-side">
        <div className="scroll">
          <h3>{visible.length ? `У кадрі: ${visible.length}` : phase === 'running' ? 'Шукаю обличчя…' : 'Учасники'}</h3>
          {faces.map((face) => (
            <div className="person-live" key={face.key}>
              <div className="head">
                <span className="avatar-dot" style={{ background: personColor(face.number - 1) }}>{face.number}</span>
                <span className="name">{face.name}</span>
                {face.speaking && <span className="chip accent">говорить</span>}
              </div>
              <div className="facts">
                <div><b style={{ color: face.found ? (face.zone === 'екран' ? 'var(--ok)' : 'var(--warn)') : 'var(--text-faint)' }}>
                  {face.found ? (ZONE_TEXT[face.zone ?? ''] ?? '—') : 'не видно'}</b><span>погляд зараз</span></div>
                <div><b>{face.attention}%</b><span>в екран за сесію</span></div>
                <div>
                  <b style={{ color: EMOTION_COLORS[face.emotion ?? ''] ?? 'var(--text)' }}>
                    {face.emotion === null ? 'вимкнено' : !face.calibrated && face.found ? 'звикаю…' : face.emotion ?? '—'}</b>
                  <span>{face.reasons.length ? face.reasons.join(' + ') : 'вираз обличчя'}</span>
                </div>
                <div><b>{face.talk}%</b><span>часу говорить</span></div>
              </div>
            </div>
          ))}
          <h3 style={{ marginTop: 8 }}>Розмова</h3>
          {captions.length === 0 ? (
            <p className="faint small">{mic || system ? 'Репліки з\'являться тут за кілька секунд після сказаного.' : 'Звук не захоплено - лише аналіз облич.'}</p>
          ) : captions.slice(-12).map((caption, index) => (
            <div className="caption-line" key={caption.id ?? `i${index}`}><b>{caption.speaker}</b>{caption.text}</div>
          ))}
        </div>
      </aside>
    </div>
  )
}
