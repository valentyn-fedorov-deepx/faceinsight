// Типи й запити до локального сервісу FaceInsight (той самий 127.0.0.1, що й сторінка).

export type Source = 'camera' | 'screen' | 'file' | 'meet'

export interface EngineStatus {
  available: boolean
  reason: string
  message: string
  fix?: string
}

export interface SpeechStatus {
  state: 'off' | 'loading' | 'ready' | 'error'
  device?: string | null
  model?: string | null
  message?: string
}

export interface Settings {
  emotions: 'all' | 'self' | 'off'
  speech: 'on' | 'off'
  language: 'auto' | 'uk' | 'en'
  avatars: 'auto' | 'off'
  keep_frames_days: string
}

export interface Status {
  version: string
  speech: SpeechStatus
  avatar: EngineStatus
  settings: Settings
  storage: { frames_mb: number; data_dir: string }
  live: string[]
}

export interface SessionCard {
  id: string
  title: string
  source: Source
  status: 'live' | 'processing' | 'ready' | 'failed'
  started_at: number
  duration: number | null
  people: number
  frames: number
  thumb: string | null
  busy: { kind: string; progress: number | null; message: string }[]
}

export interface Moment {
  kind: 'away' | 'lost' | 'expression'
  label: string
  zone?: string
  start: number
  end: number
  seconds: number
}

export interface PersonSummary {
  frames: number
  duration?: number
  visible?: number
  attention?: number
  speaking?: number
  away_count?: number
  away_longest?: number
  blinks_per_min?: number | null
  expressions?: Record<string, number> | null
  top_aus?: { code: string; name: string; value: number }[]
  moments?: Moment[]
}

export type TimelinePoint = [number, string | null, string | null, number, number]

export interface Job {
  id: string
  kind: 'file' | 'avatar'
  participant_id?: string | null
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  progress: number | null
  message: string
}

export interface Person {
  id: string
  slug: string
  name: string
  number: number | null
  thumb: string | null
  summary: PersonSummary
  timeline: TimelinePoint[]
  avatar: {
    subject: string
    ready: boolean
    scene: { attention: number | null; away: number | null; gaussians: number | null } | null
    frames: number
    enough: boolean
    job: { id: string; status: Job['status']; progress: number | null; message: string } | null
  }
}

export interface TranscriptLine {
  t: number
  end: number | null
  speaker: string
  participant: string | null
  text: string
}

export interface SessionReport {
  id: string
  title: string
  source: Source
  status: SessionCard['status']
  started_at: number
  duration: number
  emotions: boolean
  resolution: number
  people: Person[]
  transcript: TranscriptLine[]
  keywords: { word: string; count: number }[]
  speech: Record<string, { name: string; lines: number; words: number; seconds: number; wpm: number | null }>
  jobs: Job[]
  media: string | null
  engine: EngineStatus
}

export interface AvatarItem {
  subject: string
  session: string | null
  title: string
  name: string | null
  attention: number | null
  frames: number | null
  gaussians: number | null
  updated: number
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  const text = await response.text()
  const data = text ? JSON.parse(text) : {}
  if (!response.ok) throw new Error(data.detail || data.error || `${response.status}`)
  return data as T
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: body === undefined ? undefined : JSON.stringify(body),
})

export const api = {
  status: () => request<Status>('/api/status'),
  sessions: () => request<{ sessions: SessionCard[] }>('/api/sessions').then((d) => d.sessions),
  session: (id: string) => request<SessionReport>(`/api/sessions/${id}`),
  create: (source: 'camera' | 'screen', title?: string) =>
    request<{ id: string; ws: string; emotions: boolean }>('/api/sessions', json('POST', { source, title })),
  stop: (id: string) => request<{ ok: boolean; avatars: string[] }>(`/api/sessions/${id}/stop`, json('POST')),
  rename: (id: string, title: string) => request(`/api/sessions/${id}`, json('PATCH', { title })),
  renamePerson: (id: string, person: string, name: string) =>
    request(`/api/sessions/${id}`, json('PATCH', { names: { [person]: name } })),
  remove: (id: string) => request(`/api/sessions/${id}`, { method: 'DELETE' }),
  buildAvatars: (id: string) => request<{ jobs: string[] }>(`/api/sessions/${id}/avatars`, json('POST')),
  cancelJob: (id: string) => request(`/api/jobs/${id}/cancel`, json('POST')),
  avatars: () => request<{ avatars: AvatarItem[] }>('/api/avatars').then((d) => d.avatars),
  settings: () => request<Settings>('/api/settings'),
  saveSettings: (patch: Partial<Settings>) => request<Settings>('/api/settings', json('PUT', patch)),
  shutdown: () => request('/api/shutdown', json('POST')),
  upload(file: File, onProgress: (share: number) => void): Promise<{ id: string }> {
    // XHR, а не fetch: лише він показує прогрес відправлення великого відео
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', '/api/uploads')
      xhr.upload.onprogress = (event) => event.lengthComputable && onProgress(event.loaded / event.total)
      xhr.onload = () => {
        const data = JSON.parse(xhr.responseText || '{}')
        if (xhr.status >= 300) reject(new Error(data.detail || `${xhr.status}`))
        else resolve(data)
      }
      xhr.onerror = () => reject(new Error('сервіс не відповідає'))
      const form = new FormData()
      form.append('file', file)
      xhr.send(form)
    })
  },
}
