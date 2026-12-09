import { useEffect } from 'react'
import { Box, Home as HomeIcon, Settings as SettingsIcon } from 'lucide-react'
import { connectEvents, refreshStatus, useOnline, useRoute, useStatus } from './lib/store'
import { Toasts } from './components/ui'
import Home from './pages/Home'
import Live from './pages/Live'
import Session from './pages/Session'
import Avatars, { AvatarView } from './pages/Avatars'
import Settings from './pages/Settings'

function Brand() {
  return (
    <a className="brand" href="#/">
      <svg className="brand-mark" viewBox="0 0 64 64" aria-hidden="true">
        <rect width="64" height="64" rx="16" fill="#16213a" />
        <circle cx="27" cy="34" r="15" fill="none" stroke="#5b8cff" strokeWidth="5" />
        <circle cx="27" cy="34" r="5.5" fill="#5b8cff" />
        <path d="M38 23 L52 13" stroke="#34d399" strokeWidth="5" strokeLinecap="round" />
        <circle cx="53" cy="12" r="4.5" fill="#34d399" />
      </svg>
      <span className="label">FaceInsight</span>
    </a>
  )
}

function StatusPill() {
  const status = useStatus()
  const online = useOnline()
  if (!online) return <span className="chip danger"><span className="dot" />сервіс не відповідає</span>
  if (!status) return <span className="chip"><span className="spinner" style={{ width: 10, height: 10 }} />запуск…</span>
  if (status.speech.state === 'loading') {
    return <span className="chip accent" title={status.speech.message}><span className="spinner" style={{ width: 10, height: 10 }} />готую модель мови</span>
  }
  const problems = [
    !status.avatar.available && '3D-аватари недоступні',
    status.speech.state === 'error' && 'мова недоступна',
  ].filter(Boolean)
  if (problems.length) {
    return <a className="chip warn" href="#/settings" title={status.avatar.message}><span className="dot" />{problems.join(' · ')}</a>
  }
  return <span className="chip ok"><span className="dot" />готово</span>
}

export default function App() {
  const route = useRoute()
  useEffect(() => { connectEvents(); refreshStatus() }, [])
  const [page, arg] = route

  if (page === 'live') return <><Live source={arg === 'screen' ? 'screen' : 'camera'} /><Toasts /></>

  const nav = [
    { href: '#/', label: 'Головна', icon: <HomeIcon size={16} />, active: !page || page === 's' },
    { href: '#/avatars', label: 'Аватари', icon: <Box size={16} />, active: page === 'avatars' || page === 'avatar' },
    { href: '#/settings', label: 'Налаштування', icon: <SettingsIcon size={16} />, active: page === 'settings' },
  ]
  return (
    <div className="app">
      <header className="topbar">
        <Brand />
        <nav className="nav">
          {nav.map((item) => (
            <a key={item.href} href={item.href} className={item.active ? 'active' : ''} title={item.label}>{item.icon}<span className="label">{item.label}</span></a>
          ))}
        </nav>
        <span className="spacer" />
        <StatusPill />
      </header>
      {page === 's' && arg ? <Session id={arg} key={arg} />
        : page === 'avatars' ? <Avatars />
        : page === 'avatar' && arg ? <AvatarView subject={arg} />
        : page === 'settings' ? <Settings />
        : <Home />}
      <Toasts />
    </div>
  )
}
