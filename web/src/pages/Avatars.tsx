import { useEffect, useState } from 'react'
import { ArrowLeft, Box, ExternalLink } from 'lucide-react'
import { api, type AvatarItem } from '../lib/api'
import { when } from '../lib/format'
import { useStatus } from '../lib/store'
import { EngineHelp } from '../components/report'

export default function Avatars() {
  const [items, setItems] = useState<AvatarItem[] | null>(null)
  const status = useStatus()
  useEffect(() => { api.avatars().then(setItems).catch(() => setItems([])) }, [])
  return (
    <main className="page">
      <section className="hero">
        <h1>3D-аватари</h1>
        <p className="lead">Фотореалістичні голови (Gaussian Splatting на моделі FLAME), зібрані з облич у ваших сесіях.
          Кожен аватар повторює рухи, міміку й погляд з тієї розмови.</p>
      </section>
      {status && !status.avatar.available && <div style={{ marginBottom: 18 }}><EngineHelp engine={status.avatar} /></div>}
      {items === null ? <div className="row muted"><span className="spinner" />завантаження…</div>
        : items.length === 0 ? (
          <div className="empty"><Box size={28} /><b>Аватарів ще немає</b>
            <span>Аватар будується сам після сесії, де обличчя було в кадрі хоча б 15 секунд.</span></div>
        ) : (
          <div className="sessions">
            {items.map((item) => (
              <a key={item.subject} className="session-card" href={`#/avatar/${item.subject}`}>
                <div className="session-thumb">
                  <Box size={34} className="glyph" />
                  {item.attention != null && <span className="chip ok">{Math.round(item.attention)}% в екран</span>}
                </div>
                <div className="session-body">
                  <span className="title">{item.name ? `${item.name} · ` : ''}{item.title}</span>
                  <div className="session-meta">
                    <span>{when(item.updated)}</span>
                    {item.gaussians && <span>{Math.round(item.gaussians / 1000)} тис. гаусіан</span>}
                  </div>
                </div>
              </a>
            ))}
          </div>
        )}
    </main>
  )
}

export function AvatarView({ subject }: { subject: string }) {
  const session = /^meet_([0-9a-f]{12})_/.exec(subject)?.[1]
  return (
    <>
      <div className="row" style={{ position: 'fixed', top: 64, left: 18, zIndex: 25, gap: 8 }}>
        <a className="btn sm" href="#/avatars"><ArrowLeft size={14} />Усі аватари</a>
        {session && <a className="btn sm" href={`#/s/${session}`}><ExternalLink size={14} />Звіт сесії</a>}
      </div>
      <div className="viewer-full"><iframe title="3D-аватар" src={`/viewer?subject=${encodeURIComponent(subject)}`} /></div>
    </>
  )
}
