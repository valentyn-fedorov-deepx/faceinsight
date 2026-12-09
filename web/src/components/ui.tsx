// Дрібні спільні компоненти: редагований текст, модальне вікно, прогрес, мітка стану, підказки.
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { AlertTriangle, Info } from 'lucide-react'
import { useToasts } from '../lib/store'

export function Editable({ value, onSave, className = '', placeholder }: {
  value: string; onSave: (value: string) => void; className?: string; placeholder?: string
}) {
  const [text, setText] = useState(value)
  useEffect(() => setText(value), [value])
  return (
    <input
      className={`editable ${className}`}
      value={text}
      placeholder={placeholder}
      size={Math.max(4, Math.min(48, text.length + 1))}
      onChange={(event) => setText(event.target.value)}
      onBlur={() => { const clean = text.trim(); if (clean && clean !== value) onSave(clean); else setText(value) }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') (event.target as HTMLInputElement).blur()
        if (event.key === 'Escape') { setText(value); (event.target as HTMLInputElement).blur() }
      }}
      title="Натисніть, щоб змінити"
    />
  )
}

export function Modal({ title, children, onClose, actions }: {
  title: string; children: ReactNode; onClose: () => void; actions: ReactNode
}) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    ref.current?.querySelector<HTMLButtonElement>('.actions .btn')?.focus()
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div className="modal-back" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={title} ref={ref}>
        <h2>{title}</h2>
        <div className="muted">{children}</div>
        <div className="actions">{actions}</div>
      </div>
    </div>
  )
}

export function Progress({ value, indeterminate = false }: { value?: number | null; indeterminate?: boolean }) {
  const share = Math.max(0, Math.min(1, value ?? 0))
  return (
    <div className={`progress ${indeterminate || value === null || value === undefined ? 'indeterminate' : ''}`}
         role="progressbar" aria-valuenow={Math.round(share * 100)} aria-valuemin={0} aria-valuemax={100}>
      <i style={{ width: `${Math.max(3, share * 100)}%` }} />
    </div>
  )
}

export function Notice({ tone = 'accent', icon, children }: { tone?: 'accent' | 'warn' | 'plain'; icon?: ReactNode; children: ReactNode }) {
  return (
    <div className={`notice ${tone === 'plain' ? '' : tone}`}>
      <span className="notice-icon">{icon ?? (tone === 'warn' ? <AlertTriangle size={18} /> : <Info size={18} />)}</span>
      <div>{children}</div>
    </div>
  )
}

export function Toasts() {
  const toasts = useToasts()
  return (
    <div className="toasts" aria-live="polite">
      {toasts.map((t) => <div key={t.id} className={`toast ${t.error ? 'error' : ''}`}>{t.text}</div>)}
    </div>
  )
}

export function Ring({ value, size = 64, color = 'var(--ok)', label }: { value: number | null | undefined; size?: number; color?: string; label?: string }) {
  const radius = size / 2 - 6
  const length = 2 * Math.PI * radius
  const share = Math.max(0, Math.min(1, (value ?? 0) / 100))
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={label}>
      <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke="var(--bg-raised)" strokeWidth="6" />
      <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke={color} strokeWidth="6" strokeLinecap="round"
              strokeDasharray={`${length * share} ${length}`} transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      <text x="50%" y="52%" dominantBaseline="middle" textAnchor="middle" fill="var(--text)"
            style={{ font: `650 ${size / 4}px var(--font-display)` }}>
        {value === null || value === undefined ? '—' : `${Math.round(value)}%`}
      </text>
    </svg>
  )
}
