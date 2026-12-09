import { useCallback, useEffect, useRef, useState } from 'react'
import { AppWindow, Clock, FileVideo, Loader2, Users, Video } from 'lucide-react'
import { api, type SessionCard } from '../lib/api'
import { duration, SOURCE_TEXT, when } from '../lib/format'
import { go, toast, useServiceEvents, useStatus } from '../lib/store'
import { Notice, Progress } from '../components/ui'

const VIDEO_TYPES = ['video/mp4', 'video/quicktime', 'video/x-matroska', 'video/webm', 'video/avi', 'video/x-msvideo']

function statusChip(card: SessionCard) {
  if (card.status === 'live') return <span className="chip live"><span className="dot" />наживо</span>
  const file = card.busy.find((job) => job.kind === 'file')
  if (card.status === 'processing' || file) {
    return <span className="chip accent"><span className="spinner" style={{ width: 10, height: 10 }} />аналіз {file?.progress ? `${Math.round(file.progress * 100)}%` : ''}</span>
  }
  if (card.status === 'failed') return <span className="chip danger">помилка</span>
  const avatar = card.busy.find((job) => job.kind === 'avatar')
  if (avatar) return <span className="chip accent"><span className="spinner" style={{ width: 10, height: 10 }} />3D {avatar.progress ? `${Math.round(avatar.progress * 100)}%` : ''}</span>
  return null
}

function SessionTile({ card }: { card: SessionCard }) {
  const Glyph = card.source === 'file' ? FileVideo : card.source === 'camera' ? Video : AppWindow
  return (
    <a className="session-card" href={`#/s/${card.id}`}>
      <div className="session-thumb">
        {card.thumb ? <img src={card.thumb} alt="" loading="lazy" /> : <Glyph size={34} className="glyph" />}
        {statusChip(card)}
      </div>
      <div className="session-body">
        <span className="title" title={card.title}>{card.title}</span>
        <div className="session-meta">
          <span>{when(card.started_at)}</span>
          <span><Clock size={13} />{duration(card.duration)}</span>
          {card.people > 0 && <span><Users size={13} />{card.people}</span>}
        </div>
      </div>
    </a>
  )
}

export default function Home() {
  const [sessions, setSessions] = useState<SessionCard[] | null>(null)
  const [dragging, setDragging] = useState(false)
  const [upload, setUpload] = useState<{ name: string; share: number } | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const status = useStatus()

  const load = useCallback(() => { api.sessions().then(setSessions).catch(() => setSessions([])) }, [])
  useEffect(load, [load])
  const timer = useRef(0)
  useServiceEvents((event) => {
    if (['session', 'job', 'participant', 'avatar'].includes(event.type)) {
      window.clearTimeout(timer.current)
      timer.current = window.setTimeout(load, 400)
    }
  }, [load])

  const send = useCallback(async (file: File) => {
    if (!VIDEO_TYPES.includes(file.type) && !/\.(mp4|mov|mkv|webm|avi|m4v)$/i.test(file.name)) {
      toast('Це не відеофайл. Підходять MP4, MOV, MKV, WebM, AVI.', true)
      return
    }
    setUpload({ name: file.name, share: 0 })
    try {
      const { id } = await api.upload(file, (share) => setUpload({ name: file.name, share }))
      go(`/s/${id}`)
    } catch (error) {
      toast(`Не вдалося передати файл: ${(error as Error).message}`, true)
    } finally {
      setUpload(null)
    }
  }, [])

  useEffect(() => {
    let depth = 0
    const enter = (event: DragEvent) => { if (event.dataTransfer?.types.includes('Files')) { depth++; setDragging(true) } }
    const leave = () => { depth = Math.max(0, depth - 1); if (!depth) setDragging(false) }
    const over = (event: DragEvent) => event.preventDefault()
    const drop = (event: DragEvent) => {
      event.preventDefault(); depth = 0; setDragging(false)
      const file = event.dataTransfer?.files?.[0]
      if (file) send(file)
    }
    window.addEventListener('dragenter', enter)
    window.addEventListener('dragleave', leave)
    window.addEventListener('dragover', over)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragenter', enter)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('dragover', over)
      window.removeEventListener('drop', drop)
    }
  }, [send])

  return (
    <main className="page">
      {dragging && <div className="drop-overlay">Відпустіть файл - аналіз почнеться одразу</div>}
      <section className="hero">
        <h1>Що аналізуємо?</h1>
        <p className="lead">Обличчя, погляд і мова - просто на цьому комп'ютері, нічого не відправляється в мережу.
          Налаштовувати нічого не треба: система сама підлаштовується під людину й під камеру.</p>
      </section>

      <section className="sources">
        <button className="source" onClick={() => go('/live/camera')}>
          <span className="icon"><Video size={24} /></span>
          <b>Камера</b>
          <span>Ви перед камерою: репетиція виступу, співбесіди чи захисту. Зоровий контакт, вирази, темп мовлення.</span>
          <span className="hint">Почнеться одразу після дозволу на камеру</span>
        </button>
        <button className="source green" onClick={() => go('/live/screen')}>
          <span className="icon"><AppWindow size={24} /></span>
          <b>Вікно дзвінка</b>
          <span>Meet, Zoom, Teams чи будь-яка програма: усі обличчя у вікні - хто куди дивився і хто говорив.</span>
          <span className="hint">Оберіть вікно - і все. Звук дзвінка - позначкою «поділитися звуком»</span>
        </button>
        <button className={`source violet ${dragging ? 'dragging' : ''}`} onClick={() => fileInput.current?.click()}>
          <span className="icon"><FileVideo size={24} /></span>
          <b>Відеофайл</b>
          <span>Запис зустрічі, лекції чи виступу. Перетягніть файл у вікно або натисніть, щоб обрати.</span>
          <span className="hint">MP4, MOV, MKV, WebM · аналіз швидший за реальний час</span>
        </button>
        <input ref={fileInput} type="file" accept="video/*" hidden
               onChange={(event) => { const file = event.target.files?.[0]; if (file) send(file); event.target.value = '' }} />
      </section>

      {upload && (
        <div className="card section" style={{ marginTop: 18 }}>
          <div className="row" style={{ marginBottom: 10 }}><Loader2 size={16} className="spin" />
            <span>Передаю <b>{upload.name}</b> на аналіз… {Math.round(upload.share * 100)}%</span></div>
          <Progress value={upload.share} />
        </div>
      )}

      <section className="section">
        <div className="section-head">
          <h2>Нещодавні</h2>
          {sessions && sessions.length > 0 && <span className="faint small">{sessions.length} {sessions.length === 1 ? 'сесія' : 'сесій'}</span>}
        </div>
        {sessions === null ? <div className="row muted"><span className="spinner" />завантаження…</div>
          : sessions.length === 0 ? (
            <div className="empty">
              <b>Тут з'являться ваші сесії</b>
              <span>Почніть з камери, вікна дзвінка або перетягніть відеофайл.</span>
            </div>
          ) : (
            <div className="sessions">{sessions.map((card) => <SessionTile key={card.id} card={card} />)}</div>
          )}
      </section>

      {status && !status.avatar.available && (
        <div className="section">
          <Notice tone="plain">
            <b>3D-аватари зараз не будуються</b> - {status.avatar.message}. Аналіз, звіти й готові 3D-сцени
            працюють як звичайно. <a href="#/settings">Як увімкнути</a>
          </Notice>
        </div>
      )}
      <p className="faint small section">Готові звіти: {SOURCE_TEXT.camera.toLowerCase()}, вікно дзвінка, відеофайли й зустрічі з розширення Google Meet.</p>
    </main>
  )
}
