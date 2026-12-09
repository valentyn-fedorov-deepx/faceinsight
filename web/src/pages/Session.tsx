import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowLeft, CalendarDays, Clock, Download, FileVideo, Trash2, Users } from 'lucide-react'
import { api, type SessionReport } from '../lib/api'
import { clock, duration, personColor, SOURCE_TEXT, when } from '../lib/format'
import { go, toast, useServiceEvents } from '../lib/store'
import { Editable, Modal, Notice, Progress } from '../components/ui'
import { Moments, PersonCard, ThreeD, Timeline, Transcript } from '../components/report'

interface ViewerWindow extends Window { seekToTime?: (epoch: number) => void }

export default function Session({ id }: { id: string }) {
  const [report, setReport] = useState<SessionReport | null>(null)
  const [missing, setMissing] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [cursor, setCursor] = useState<number | null>(null)
  const [activeAvatar, setActiveAvatar] = useState<string | null>(null)
  const frameRef = useRef<HTMLIFrameElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)

  const load = useCallback(() => {
    api.session(id).then((data) => { setReport(data); setMissing(false) }).catch(() => setMissing(true))
  }, [id])
  useEffect(load, [load])
  const timer = useRef(0)
  useServiceEvents((event) => {
    if (event.session !== id) return
    if (event.type === 'session' && event.status === 'deleted') { go('/'); return }
    if (['job', 'session', 'caption', 'avatar', 'participant'].includes(event.type)) {
      window.clearTimeout(timer.current)
      timer.current = window.setTimeout(load, event.type === 'job' ? 1200 : 400)
    }
  }, [id, load])

  const seek = useCallback((t: number) => {
    setCursor(t)
    if (!report) return
    const viewer = frameRef.current?.contentWindow as ViewerWindow | null
    if (viewer?.seekToTime) {
      viewer.seekToTime(report.started_at + t)
      frameRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    } else if (videoRef.current) {
      videoRef.current.currentTime = t
      videoRef.current.play().catch(() => {})
      videoRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' })
    } else {
      document.getElementById('replay')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }, [report])

  if (missing) {
    return <main className="page"><div className="empty"><b>Сесію не знайдено</b><a href="#/">До головної</a></div></main>
  }
  if (!report) return <main className="page"><div className="row muted"><span className="spinner" />завантаження звіту…</div></main>

  const fileJob = [...report.jobs].reverse().find((job) => job.kind === 'file')
  const processing = report.status === 'processing' || (fileJob && (fileJob.status === 'running' || fileJob.status === 'queued'))
  const anyReady = report.people.some((p) => p.avatar.ready)

  const remove = async () => {
    await api.remove(id)
    toast('Сесію та всі її файли видалено')
    go('/')
  }

  return (
    <main className="page">
      <a href="#/" className="row muted small" style={{ gap: 6, marginBottom: 14, width: 'fit-content' }}><ArrowLeft size={15} />Усі сесії</a>
      <div className="report-head">
        <div style={{ minWidth: 0 }}>
          <h1><Editable value={report.title} onSave={(title) => api.rename(id, title).then(load)} /></h1>
          <div className="meta-line">
            <span><CalendarDays size={15} />{when(report.started_at)}</span>
            <span><Clock size={15} />{duration(report.duration)}</span>
            <span><FileVideo size={15} />{SOURCE_TEXT[report.source] ?? report.source}</span>
            <span><Users size={15} />{report.people.length} {report.people.length === 1 ? 'людина' : 'людей'}</span>
            {report.status === 'live' && <span className="chip live"><span className="dot" />триває</span>}
          </div>
        </div>
        <div className="row">
          <a className="btn" href={`/api/sessions/${id}/export.csv`}><Download size={15} />CSV</a>
          <a className="btn" href={`/api/sessions/${id}/export.json`}><Download size={15} />JSON</a>
          <button className="btn ghost" onClick={() => setConfirmDelete(true)} title="Видалити сесію"><Trash2 size={16} /></button>
        </div>
      </div>

      {processing && (
        <div className="card section" style={{ marginTop: 20 }}>
          <div className="row" style={{ justifyContent: 'space-between', marginBottom: 10 }}>
            <span><span className="spinner" style={{ display: 'inline-block', verticalAlign: -3, marginRight: 8 }} />
              Аналізую запис{fileJob?.message ? `: ${fileJob.message}` : '…'}</span>
            <span className="muted">{fileJob?.progress ? `${Math.round(fileJob.progress * 100)}%` : ''}</span>
          </div>
          <Progress value={fileJob?.progress ?? null} />
          <p className="faint small" style={{ marginTop: 8 }}>Звіт наповнюється сам - можна закрити вікно, аналіз продовжиться.</p>
        </div>
      )}
      {report.status === 'failed' && (
        <div className="section"><Notice tone="warn">Аналіз не вдався: {fileJob?.message || 'невідома помилка'}. Перевірте, чи файл відкривається у звичайному плеєрі.</Notice></div>
      )}

      <nav className="subnav">
        <a href="#overview" onClick={(e) => { e.preventDefault(); document.getElementById('overview')?.scrollIntoView({ behavior: 'smooth' }) }}>Огляд</a>
        <a href="#timeline" onClick={(e) => { e.preventDefault(); document.getElementById('timeline')?.scrollIntoView({ behavior: 'smooth' }) }}>Хронологія</a>
        <a href="#replay" onClick={(e) => { e.preventDefault(); document.getElementById('replay')?.scrollIntoView({ behavior: 'smooth' }) }}>{anyReady ? '3D' : 'Відтворення'}</a>
        <a href="#moments" onClick={(e) => { e.preventDefault(); document.getElementById('moments')?.scrollIntoView({ behavior: 'smooth' }) }}>Моменти</a>
        <a href="#talk" onClick={(e) => { e.preventDefault(); document.getElementById('talk')?.scrollIntoView({ behavior: 'smooth' }) }}>Розмова</a>
      </nav>

      <section className="section" id="overview">
        {report.people.length === 0 ? (
          <div className="empty">{processing ? 'Облич ще не знайдено - аналіз триває.' : 'У цій сесії не знайдено облич.'}</div>
        ) : (
          <div className={`people ${report.people.length === 1 ? 'single' : ''}`}>
            {report.people.map((person, index) => (
              <PersonCard key={person.id} person={person} index={index} emotions={report.emotions} sessionId={id} onRenamed={load} />
            ))}
          </div>
        )}
      </section>

      {report.people.length > 0 && (
        <section className="section card" id="timeline">
          <div className="section-head"><h2>Хронологія</h2><span className="faint small">натисніть на смугу, щоб перейти до моменту</span></div>
          <Timeline report={report} cursor={cursor} onSeek={seek} />
        </section>
      )}

      <section className="section" id="replay">
        <div className="section-head"><h2>{anyReady ? 'Розмова у 3D' : 'Відтворення'}</h2>
          {cursor !== null && <span className="chip accent">{clock(cursor)}</span>}</div>
        {report.media && (
          <video ref={videoRef} src={report.media} controls className="viewer-frame" style={{ height: 'auto', maxHeight: 560, marginBottom: 14 }} />
        )}
        {!report.media && !anyReady && cursor !== null && report.people.some((p) => p.thumb) && (
          <div className="row wrap" style={{ gap: 12, marginBottom: 14 }}>
            {report.people.filter((p) => p.thumb).map((person, index) => (
              <figure key={person.id} style={{ margin: 0 }}>
                <img src={`/api/sessions/${id}/people/${person.slug}/frame?t=${cursor.toFixed(2)}`} alt="" width={200} height={200}
                     style={{ borderRadius: 12, objectFit: 'cover', border: `2px solid ${personColor(index)}` }} />
                <figcaption className="small muted">{person.name} · {clock(cursor)}</figcaption>
              </figure>
            ))}
          </div>
        )}
        <ThreeD report={report} frameRef={frameRef} active={activeAvatar} onActive={setActiveAvatar} onChanged={load} />
      </section>

      {report.people.length > 0 && (
        <section className="section card" id="moments">
          <div className="section-head"><h2>Моменти</h2></div>
          <Moments report={report} onSeek={seek} />
        </section>
      )}

      <section className="section card" id="talk">
        <div className="section-head"><h2>Розмова</h2></div>
        <Transcript report={report} onSeek={seek} />
      </section>

      <p className="faint small section">Як читати звіт: вирази обличчя - це вирази, а не почуття; «дивився повз екран» - це напрямок погляду,
        а не неуважність. Система нічого не вирішує за людину й нікого не впізнає - лише показує, що видно на відео.</p>

      {confirmDelete && (
        <Modal title="Видалити сесію?" onClose={() => setConfirmDelete(false)} actions={<>
          <button className="btn ghost" onClick={() => setConfirmDelete(false)}>Скасувати</button>
          <button className="btn danger" onClick={remove}>Видалити назавжди</button>
        </>}>
          Зникнуть аналіз, розмова й кадри облич цієї сесії. Готові 3D-сцени лишаться в галереї аватарів.
        </Modal>
      )}
    </main>
  )
}
