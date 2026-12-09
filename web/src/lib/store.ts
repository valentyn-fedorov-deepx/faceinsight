// Живий стан програми: статус рушіїв і події сервісу (SSE). Компоненти підписуються через хуки.
import { useEffect, useState, useSyncExternalStore } from 'react'
import { api, type Status } from './api'

type Listener = () => void
export interface ServiceEvent { type: string; [key: string]: unknown }

let status: Status | null = null
let online = true
const listeners = new Set<Listener>()
const eventListeners = new Set<(event: ServiceEvent) => void>()

function emit() { listeners.forEach((listener) => listener()) }

export async function refreshStatus() {
  try {
    status = await api.status()
    online = true
  } catch {
    online = false
  }
  emit()
}

let source: EventSource | null = null
export function connectEvents() {
  if (source) return
  source = new EventSource('/api/events')
  source.onopen = () => { if (!online) { online = true; refreshStatus() } }
  source.onerror = () => { online = false; emit() }
  source.onmessage = (message) => {
    let event: ServiceEvent
    try { event = JSON.parse(message.data) } catch { return }
    if (event.type === 'engine' || event.type === 'settings') refreshStatus()
    eventListeners.forEach((listener) => listener(event))
  }
}

export function useStatus() {
  return useSyncExternalStore(
    (listener) => { listeners.add(listener); return () => listeners.delete(listener) },
    () => status,
  )
}

export function useOnline() {
  return useSyncExternalStore(
    (listener) => { listeners.add(listener); return () => listeners.delete(listener) },
    () => online,
  )
}

/** Підписка на події сервісу (сесії, задачі, репліки) на час життя компонента. */
export function useServiceEvents(handler: (event: ServiceEvent) => void, deps: unknown[] = []) {
  useEffect(() => {
    eventListeners.add(handler)
    return () => { eventListeners.delete(handler) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
}

/** Хеш-маршрутизація: #/, #/s/<id>, #/live/<source>, #/avatars, #/settings */
export function useRoute(): string[] {
  const read = () => (window.location.hash.replace(/^#\/?/, '') || '').split('/').filter(Boolean)
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const onChange = () => setRoute(read())
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return route
}

export const go = (path: string) => { window.location.hash = path }

// повідомлення в кутку
export interface Toast { id: number; text: string; error?: boolean }
let toasts: Toast[] = []
const toastListeners = new Set<Listener>()
export function toast(text: string, error = false) {
  const item = { id: Date.now() + Math.random(), text, error }
  toasts = [...toasts, item]
  toastListeners.forEach((l) => l())
  setTimeout(() => { toasts = toasts.filter((t) => t.id !== item.id); toastListeners.forEach((l) => l()) }, error ? 7000 : 4000)
}
export function useToasts() {
  return useSyncExternalStore((l) => { toastListeners.add(l); return () => toastListeners.delete(l) }, () => toasts)
}
