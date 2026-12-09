// Підписи, кольори й формати - одні для всіх екранів, щоб зона «вбік» скрізь була однакова.

export const ZONE_COLORS: Record<string, string> = {
  'екран': 'var(--zone-screen)',
  'ліворуч': 'var(--zone-side)',
  'праворуч': 'var(--zone-side)',
  'вниз': 'var(--zone-down)',
  'вгору': 'var(--zone-up)',
}
export const ZONE_HEX: Record<string, string> = {
  'екран': '#34d399', 'ліворуч': '#f5a524', 'праворуч': '#f5a524', 'вниз': '#e8c547', 'вгору': '#a48bff',
}
export const ZONE_TEXT: Record<string, string> = {
  'екран': 'в екран', 'ліворуч': 'ліворуч', 'праворуч': 'праворуч', 'вниз': 'вниз', 'вгору': 'вгору',
}
export const EMOTION_COLORS: Record<string, string> = {
  'радість': '#34d399', 'здивування': '#f5c542', 'сум': '#60a5fa', 'гнів': '#f2626b', 'страх': '#a48bff',
  'огида': '#a3e635', 'презирство': '#fb923c', 'нейтральність': '#64748b', 'профіль': '#334155',
}
export const PERSON_COLORS = ['#7aa2ff', '#34d399', '#f5a524', '#f472b6', '#a48bff', '#22d3ee', '#fb923c', '#e8c547']

export const personColor = (index: number) => PERSON_COLORS[index % PERSON_COLORS.length]

export function clock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !isFinite(seconds)) return '—'
  const s = Math.max(0, Math.round(seconds))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const r = s % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}` : `${m}:${String(r).padStart(2, '0')}`
}

export function duration(seconds: number | null | undefined): string {
  if (!seconds) return '—'
  if (seconds < 60) return `${Math.round(seconds)} с`
  const m = Math.round(seconds / 60)
  return m < 60 ? `${m} хв` : `${Math.floor(m / 60)} год ${m % 60} хв`
}

export function when(epoch: number): string {
  const date = new Date(epoch * 1000)
  const today = new Date()
  const yesterday = new Date(today.getTime() - 86400000)
  const time = date.toLocaleTimeString('uk-UA', { hour: '2-digit', minute: '2-digit' })
  if (date.toDateString() === today.toDateString()) return `сьогодні, ${time}`
  if (date.toDateString() === yesterday.toDateString()) return `учора, ${time}`
  return `${date.toLocaleDateString('uk-UA', { day: 'numeric', month: 'long' })}, ${time}`
}

export const SOURCE_TEXT: Record<string, string> = {
  camera: 'Камера', screen: 'Вікно дзвінка', file: 'Відеофайл', meet: 'Google Meet',
}

export const initials = (name: string) =>
  name.split(/\s+/).filter(Boolean).slice(0, 2).map((part) => part[0]?.toUpperCase()).join('') || '?'

export function plural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10, mod100 = n % 100
  if (mod10 === 1 && mod100 !== 11) return one
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few
  return many
}
