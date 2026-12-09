// Частини звіту сесії: картка людини, хронологія, моменти, розмова, 3D.
import { useMemo, useRef, useState, type ReactElement, type RefObject } from 'react'
import { Box, Eye, EyeOff, Hammer, MessageSquare, Search, Smile, X } from 'lucide-react'
import type { EngineStatus, Moment, Person, SessionReport, TimelinePoint, TranscriptLine } from '../lib/api'
import { api } from '../lib/api'
import { clock, EMOTION_COLORS, personColor, plural, ZONE_HEX } from '../lib/format'
import { toast } from '../lib/store'
import { Editable, Notice, Progress, Ring } from './ui'

// ---------------------------------------------------------------- людина
export function PersonCard({ person, index, emotions, sessionId, onRenamed }: {
  person: Person; index: number; emotions: boolean; sessionId: string; onRenamed: () => void
}) {
  const s = person.summary
  const expressions = Object.entries(s.expressions ?? {}).filter(([name]) => name !== 'нейтральність')
  const neutral = s.expressions?.['нейтральність']
  return (
    <article className="card person">
      <div className="person-head">
        {person.thumb ? <img className="person-photo" src={person.thumb} alt="" />
          : <span className="avatar-dot" style={{ width: 52, height: 52, fontSize: 18, borderRadius: 14, background: personColor(index) }}>{index + 1}</span>}
        <div style={{ minWidth: 0 }}>
          <div className="name">
            <Editable value={person.name} onSave={(name) => api.renamePerson(sessionId, person.id, name).then(onRenamed)} />
          </div>
          <div className="faint small">обличчя в кадрі {Math.round(s.visible ?? 0)}% часу</div>
        </div>
        <span style={{ flex: 1 }} />
        <Ring value={s.attention} size={62} color={(s.attention ?? 0) >= 70 ? 'var(--ok)' : 'var(--warn)'} label="в екран" />
      </div>
      <div className="kpis">
        <div className="kpi"><b>{Math.round(s.attention ?? 0)}%</b><span>дивився в екран, коли обличчя видно</span></div>
        <div className="kpi"><b>{s.away_count ?? 0}</b><span>{plural(s.away_count ?? 0, 'раз', 'рази', 'разів')} відводив погляд{s.away_longest ? ` · найдовше ${s.away_longest.toFixed(1)} с` : ''}</span></div>
        <div className="kpi"><b>{Math.round(s.speaking ?? 0)}%</b><span>часу рухав губами (говорив)</span></div>
      </div>
      {emotions ? (
        <div>
          <h3 style={{ marginBottom: 10 }}>Вирази обличчя</h3>
          {expressions.length === 0 ? <p className="faint small">Здебільшого спокійне обличчя{neutral ? ` (${Math.round(neutral)}% часу)` : ''}.</p> : (
            <div className="bars">
              {expressions.slice(0, 4).map(([name, value]) => (
                <div className="bar-row" key={name}>
                  <span>{name}</span>
                  <span className="track"><i style={{ width: `${Math.min(100, value * 2)}%`, background: EMOTION_COLORS[name] ?? '#64748b' }} /></span>
                  <b>{Math.round(value)}%</b>
                </div>
              ))}
              {neutral !== undefined && <div className="faint small">спокійне обличчя - {Math.round(neutral)}% часу</div>}
            </div>
          )}
          {s.top_aus && s.top_aus.length > 0 && (
            <div className="row wrap" style={{ marginTop: 12, gap: 6 }} title="Мімічні одиниці FACS, які найчастіше працювали">
              {s.top_aus.slice(0, 4).map((au) => <span key={au.code} className="au-chip"><b>{au.code}</b>{au.name.toLowerCase()}</span>)}
            </div>
          )}
        </div>
      ) : <p className="faint small"><EyeOff size={13} style={{ verticalAlign: -2 }} /> Вирази облич для цієї сесії не аналізувались (налаштування).</p>}
      {s.blinks_per_min !== null && s.blinks_per_min !== undefined && (
        <div className="faint small">Моргання: {s.blinks_per_min} на хвилину</div>
      )}
    </article>
  )
}

// ---------------------------------------------------------------- хронологія
function runs(points: TimelinePoint[], value: (p: TimelinePoint) => string | null) {
  const out: { start: number; length: number; value: string | null }[] = []
  points.forEach((point, index) => {
    const v = value(point)
    const last = out[out.length - 1]
    if (last && last.value === v) last.length += 1
    else out.push({ start: index, length: 1, value: v })
  })
  return out
}

function Lane({ points, color, title, onSeek, onHover }: {
  points: TimelinePoint[]; color: (p: TimelinePoint) => string | null; title: string
  onSeek: (index: number) => void; onHover: (index: number | null, x: number) => void
}) {
  const segments = useMemo(() => runs(points, color), [points, color])
  const ref = useRef<HTMLDivElement>(null)
  const indexAt = (clientX: number) => {
    const box = ref.current!.getBoundingClientRect()
    return Math.max(0, Math.min(points.length - 1, Math.floor(((clientX - box.left) / box.width) * points.length)))
  }
  return (
    <div className="tl-lane" ref={ref} aria-label={title}
         onClick={(event) => onSeek(indexAt(event.clientX))}
         onMouseMove={(event) => onHover(indexAt(event.clientX), event.clientX - ref.current!.getBoundingClientRect().left)}
         onMouseLeave={() => onHover(null, 0)}>
      <svg viewBox={`0 0 ${Math.max(points.length, 1)} 1`} preserveAspectRatio="none">
        {segments.map((segment) => segment.value && (
          <rect key={segment.start} x={segment.start} y={0} width={segment.length + 0.02} height={1} fill={segment.value} />
        ))}
      </svg>
    </div>
  )
}

const zoneColor = (p: TimelinePoint) => (p[4] ? ZONE_HEX[p[1] ?? ''] ?? '#3a4560' : null)
const talkColor = (p: TimelinePoint) => (p[4] && p[3] > 0.25 ? `rgba(91,140,255,${Math.min(1, 0.35 + p[3])})` : null)
const emotionColor = (p: TimelinePoint) => (p[4] && p[2] && p[2] !== 'нейтральність' ? EMOTION_COLORS[p[2]] ?? null : null)

export function Timeline({ report, cursor, onSeek }: { report: SessionReport; cursor: number | null; onSeek: (t: number) => void }) {
  const [hover, setHover] = useState<{ person: number; index: number; x: number; y: number } | null>(null)
  const step = report.resolution
  const total = report.duration
  const tick = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600].find((s) => total / s <= 9) ?? 3600
  const ticks = Array.from({ length: Math.floor(total / tick) + 1 }, (_, i) => i * tick)
  const container = useRef<HTMLDivElement>(null)
  return (
    <div className="timeline" ref={container}>
      <div className="tl-axis">{ticks.map((t) => <span key={t} style={{ left: `${(t / total) * 100}%` }}>{clock(t)}</span>)}</div>
      {report.people.map((person, personIndex) => {
        const lanes = [
          { title: 'Погляд', color: zoneColor },
          { title: 'Мовлення', color: talkColor },
          ...(report.emotions ? [{ title: 'Вирази', color: emotionColor }] : []),
        ]
        return (
          <div key={person.id}>
            <div className="tl-row"><span className="tl-label person" style={{ color: personColor(personIndex) }}>{person.name}</span><span /></div>
            {lanes.map((lane) => (
              <div className="tl-row" key={lane.title}>
                <span className="tl-label">{lane.title}</span>
                <Lane points={person.timeline} color={lane.color} title={`${person.name}: ${lane.title}`}
                      onSeek={(index) => onSeek(index * step)}
                      onHover={(index, x) => setHover(index === null ? null : {
                        person: personIndex, index, x: x + 150,
                        y: (container.current?.querySelectorAll('.tl-lane')[0] as HTMLElement | undefined)?.offsetTop ?? 0,
                      })} />
              </div>
            ))}
          </div>
        )
      })}
      {cursor !== null && <div className="tl-cursor" style={{ left: `calc((100% - 150px) * ${Math.min(1, cursor / total)})` }} />}
      {hover && (() => {
        const point = report.people[hover.person].timeline[hover.index]
        if (!point) return null
        return (
          <div className="tl-tip" style={{ left: Math.min(hover.x + 12, (container.current?.clientWidth ?? 600) - 220), top: -8 }}>
            <b>{clock(point[0])}</b> · {report.people[hover.person].name}<br />
            {point[4] ? <>погляд: {point[1] ?? '—'}{report.emotions && point[2] ? ` · ${point[2]}` : ''}{point[3] > 0.25 ? ' · говорить' : ''}</> : 'обличчя не видно'}
          </div>
        )
      })()}
      <div className="legend">
        <span><i style={{ background: ZONE_HEX['екран'] }} />в екран</span>
        <span><i style={{ background: ZONE_HEX['ліворуч'] }} />вбік</span>
        <span><i style={{ background: ZONE_HEX['вниз'] }} />вниз</span>
        <span><i style={{ background: ZONE_HEX['вгору'] }} />вгору</span>
        <span><i style={{ background: '#3a4560' }} />обличчя не видно</span>
        <span><i style={{ background: 'rgba(91,140,255,0.9)' }} />говорить</span>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- моменти
const KIND_ICON: Record<Moment['kind'], ReactElement> = {
  away: <Eye size={15} color="var(--warn)" />, lost: <EyeOff size={15} color="var(--text-faint)" />,
  expression: <Smile size={15} color="var(--ok)" />,
}

export function Moments({ report, onSeek }: { report: SessionReport; onSeek: (t: number) => void }) {
  const [filter, setFilter] = useState<'all' | Moment['kind']>('all')
  const all = useMemo(() => report.people.flatMap((person, index) =>
    (person.summary.moments ?? []).map((moment) => ({ ...moment, person: person.name, index })))
    .sort((a, b) => a.start - b.start), [report])
  const shown = all.filter((m) => filter === 'all' || m.kind === filter)
  const count = (kind: Moment['kind']) => all.filter((m) => m.kind === kind).length
  if (!all.length) return <p className="muted">Нічого особливого: погляд здебільшого в екрані, обличчя весь час у кадрі.</p>
  return (
    <div>
      <div className="segmented" style={{ marginBottom: 12 }}>
        <button className={filter === 'all' ? 'on' : ''} onClick={() => setFilter('all')}>Усі · {all.length}</button>
        <button className={filter === 'away' ? 'on' : ''} onClick={() => setFilter('away')}>Погляд повз екран · {count('away')}</button>
        {report.emotions && <button className={filter === 'expression' ? 'on' : ''} onClick={() => setFilter('expression')}>Вирази · {count('expression')}</button>}
        <button className={filter === 'lost' ? 'on' : ''} onClick={() => setFilter('lost')}>Немає в кадрі · {count('lost')}</button>
      </div>
      <div className="moments">
        {shown.slice(0, 200).map((moment, i) => (
          <button className="moment" key={i} onClick={() => onSeek(moment.start)}>
            <span className="t">{clock(moment.start)}</span>
            {KIND_ICON[moment.kind]}
            <span><b>{moment.label}</b> <span className="muted">{moment.seconds.toFixed(1)} с</span></span>
            {report.people.length > 1 && <span className="who" style={{ color: personColor(moment.index) }}>{moment.person}</span>}
          </button>
        ))}
      </div>
      <p className="faint small" style={{ marginTop: 10 }}>Це те, що видно на відео, а не оцінка людини: «дивився вбік» може означати нотатки, другий монітор чи роздуми.</p>
    </div>
  )
}

// ---------------------------------------------------------------- розмова
function highlight(text: string, query: string) {
  if (!query) return text
  const parts = text.split(new RegExp(`(${query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'ig'))
  return parts.map((part, i) => (part.toLowerCase() === query.toLowerCase() ? <mark key={i}>{part}</mark> : part))
}

export function Transcript({ report, onSeek }: { report: SessionReport; onSeek: (t: number) => void }) {
  const [query, setQuery] = useState('')
  const lines: TranscriptLine[] = report.transcript
  const colors = new Map(report.people.map((person, index) => [person.id, personColor(index)]))
  const shown = query ? lines.filter((line) => line.text.toLowerCase().includes(query.toLowerCase())) : lines
  const speakers = Object.entries(report.speech).sort((a, b) => b[1].words - a[1].words)
  if (!lines.length) {
    return <p className="muted"><MessageSquare size={15} style={{ verticalAlign: -2 }} /> {report.source === 'file'
      ? 'У записі немає мови або звукової доріжки.' : 'Звук у цій сесії не записувався або ніхто не говорив.'}</p>
  }
  return (
    <div className="grid" style={{ gridTemplateColumns: 'minmax(0, 2fr) minmax(220px, 1fr)', alignItems: 'start' }}>
      <div>
        <div className="row" style={{ marginBottom: 10 }}>
          <Search size={16} className="faint" />
          <input className="input" style={{ flex: 1 }} placeholder="Пошук у розмові" value={query} onChange={(e) => setQuery(e.target.value)} />
          {query && <button className="icon-btn" onClick={() => setQuery('')}><X size={16} /></button>}
        </div>
        <div className="transcript">
          {shown.map((line, i) => (
            <div className="line" key={i} onClick={() => onSeek(line.t)}>
              <span className="t">{clock(line.t)}</span>
              <span className="who" style={{ color: (line.participant && colors.get(line.participant)) || '#9db8ff' }}>{line.speaker}</span>
              <span>{highlight(line.text, query)}</span>
            </div>
          ))}
          {!shown.length && <p className="faint">Нічого не знайдено.</p>}
        </div>
      </div>
      <div className="stack">
        <div className="card flat">
          <h3 style={{ marginBottom: 10 }}>Хто скільки говорив</h3>
          {speakers.map(([key, item]) => (
            <div key={key} className="row" style={{ justifyContent: 'space-between', padding: '4px 0' }}>
              <span>{item.name}</span>
              <span className="muted small">{item.words} {plural(item.words, 'слово', 'слова', 'слів')}{item.wpm ? ` · ${item.wpm} сл/хв` : ''}</span>
            </div>
          ))}
        </div>
        {report.keywords.length > 0 && (
          <div className="card flat">
            <h3 style={{ marginBottom: 10 }}>Про що говорили</h3>
            <div className="row wrap" style={{ gap: 6 }}>
              {report.keywords.map((k) => <button key={k.word} className="chip" style={{ cursor: 'pointer' }} onClick={() => setQuery(k.word)}>{k.word} <b>{k.count}</b></button>)}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- 3D
export function EngineHelp({ engine }: { engine: EngineStatus }) {
  return (
    <Notice tone="warn">
      <b>3D-аватари зараз не будуються:</b> {engine.message}.
      {engine.fix && <div style={{ marginTop: 6 }}>Як увімкнути: {engine.fix.split('bcdedit').length > 1
        ? <>PowerShell від імені адміністратора → <code>bcdedit /set hypervisorlaunchtype auto</code> → перезавантажити комп'ютер.</>
        : engine.fix}</div>}
      <div className="faint small" style={{ marginTop: 6 }}>Кадри для 3D збережено - аватар можна буде побудувати пізніше однією кнопкою.</div>
    </Notice>
  )
}

export function ThreeD({ report, frameRef, active, onActive, onChanged }: {
  report: SessionReport; frameRef: RefObject<HTMLIFrameElement | null>; active: string | null
  onActive: (subject: string) => void; onChanged: () => void
}) {
  const ready = report.people.filter((p) => p.avatar.ready)
  const pending = report.people.filter((p) => !p.avatar.ready)
  const current = ready.find((p) => p.avatar.subject === active) ?? ready[0]
  const build = async () => {
    try {
      const result = await api.buildAvatars(report.id)
      toast(result.jobs.length ? 'Збірку 3D-аватарів поставлено в чергу' : 'Нема для кого будувати: замало кадрів обличчя')
      onChanged()
    } catch (error) {
      toast(`3D: ${(error as Error).message}`, true)
    }
  }
  return (
    <div className="stack" style={{ gap: 14 }}>
      {current && (
        <>
          {ready.length > 1 && (
            <div className="tabs">
              {ready.map((p) => (
                <button key={p.id} className={`btn sm ${p === current ? 'primary' : ''}`} onClick={() => onActive(p.avatar.subject)}>
                  {p.name}{p.avatar.scene?.attention != null ? ` · ${Math.round(p.avatar.scene.attention)}% в екран` : ''}
                </button>
              ))}
            </div>
          )}
          <iframe ref={frameRef} className="viewer-frame" title="3D-сцена погляду" src={`/viewer?subject=${encodeURIComponent(current.avatar.subject)}`} />
          <p className="faint small">Голова повторює рухи з розмови, промені з очей показують, куди людина дивилась. Тягніть мишею, щоб обійти сцену; пробіл - пауза.</p>
        </>
      )}
      {pending.map((person) => {
        const job = person.avatar.job
        const running = job && (job.status === 'queued' || job.status === 'running')
        return (
          <div className="card flat row" key={person.id} style={{ gap: 14 }}>
            <Box size={20} className="faint" />
            <div style={{ flex: 1 }}>
              <b>{person.name}</b>
              <div className="muted small">
                {running ? `${job!.message || 'у черзі'}`
                  : job?.status === 'failed' ? `не вдалося: ${job.message}`
                  : !person.avatar.enough ? `замало кадрів обличчя для 3D (${person.avatar.frames} з 60 - це ~15 с у кадрі)`
                  : !report.engine.available ? 'кадри збережено, рушій 3D зараз недоступний'
                  : 'ще не будувався'}
              </div>
              {running && <div style={{ marginTop: 8 }}><Progress value={job!.progress} /></div>}
            </div>
            {running && <button className="btn sm ghost" onClick={() => api.cancelJob(job!.id).then(onChanged)}>Скасувати</button>}
            {!running && person.avatar.enough && report.engine.available && (
              <button className="btn sm" onClick={build}><Hammer size={14} />Побудувати</button>
            )}
          </div>
        )
      })}
      {pending.some((p) => p.avatar.enough) && !report.engine.available && <EngineHelp engine={report.engine} />}
      {!ready.length && !pending.length && <p className="muted">У сесії немає облич для 3D.</p>}
    </div>
  )
}
