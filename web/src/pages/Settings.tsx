import { useEffect, useState } from 'react'
import { Power } from 'lucide-react'
import { api, type Settings as SettingsType } from '../lib/api'
import { refreshStatus, toast, useStatus } from '../lib/store'
import { Modal, Notice } from '../components/ui'
import { EngineHelp } from '../components/report'

function Segmented<T extends string>({ value, options, onChange }: { value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return (
    <div className="segmented" role="radiogroup">
      {options.map(([key, label]) => (
        <button key={key} role="radio" aria-checked={value === key} className={value === key ? 'on' : ''} onClick={() => onChange(key)}>{label}</button>
      ))}
    </div>
  )
}

export default function Settings() {
  const [settings, setSettings] = useState<SettingsType | null>(null)
  const [quit, setQuit] = useState(false)
  const status = useStatus()
  useEffect(() => { api.settings().then(setSettings) }, [])
  const save = async (patch: Partial<SettingsType>) => {
    setSettings((s) => (s ? { ...s, ...patch } : s))
    try { setSettings(await api.saveSettings(patch)); refreshStatus() } catch (e) { toast(`Не збережено: ${(e as Error).message}`, true) }
  }
  if (!settings) return <main className="page page-narrow"><div className="row muted"><span className="spinner" />завантаження…</div></main>
  return (
    <main className="page page-narrow">
      <section className="hero"><h1>Налаштування</h1>
        <p className="lead">Типові значення підходять більшості - змінювати нічого не обов'язково.</p></section>

      <section className="card">
        <h3>Аналіз</h3>
        <div className="setting">
          <div className="label"><b>Вирази облич</b><span>Для співбесід, роботи й навчання законодавство ЄС про ШІ забороняє розпізнавати емоції - тоді лишайте «лише мої» або «вимкнено». Погляд і мовлення аналізуються завжди.</span></div>
          <Segmented value={settings.emotions} onChange={(emotions) => save({ emotions })}
                     options={[['all', 'усіх'], ['self', 'лише мої'], ['off', 'вимкнено']]} />
        </div>
        <div className="setting">
          <div className="label"><b>Розпізнавання мови</b><span>Стенограма й «хто говорив». Звук не залишає комп'ютер.
            {status?.speech.state === 'ready' && <> Модель: {status.speech.model} на {status.speech.device === 'cuda' ? 'GPU' : 'процесорі'}.</>}
            {status?.speech.state === 'loading' && <> Готую модель… {status.speech.message}</>}</span></div>
          <Segmented value={settings.speech} onChange={(speech) => save({ speech })} options={[['on', 'увімкнено'], ['off', 'вимкнено']]} />
        </div>
        <div className="setting">
          <div className="label"><b>Мова розмов</b><span>«Авто» розрізняє українську й англійську в кожній репліці.</span></div>
          <Segmented value={settings.language} onChange={(language) => save({ language })}
                     options={[['auto', 'авто'], ['uk', 'українська'], ['en', 'англійська']]} />
        </div>
      </section>

      <section className="card section">
        <h3>3D-аватари</h3>
        <div className="setting">
          <div className="label"><b>Будувати після сесії</b><span>Аватар з'являється сам, якщо обличчя було в кадрі хоча б 15 секунд. Навчання займає ~15-25 хвилин на GPU.</span></div>
          <Segmented value={settings.avatars} onChange={(avatars) => save({ avatars })} options={[['auto', 'автоматично'], ['off', 'не будувати']]} />
        </div>
        <div style={{ paddingTop: 12 }}>
          {status?.avatar.available ? <Notice tone="plain">Рушій 3D готовий: HRAvatar (CUDA) у Linux-підсистемі.</Notice>
            : status ? <EngineHelp engine={status.avatar} /> : null}
        </div>
      </section>

      <section className="card section">
        <h3>Дані</h3>
        <div className="setting">
          <div className="label"><b>Де зберігається</b><span className="mono">{status?.storage.data_dir}</span></div>
        </div>
        <div className="setting">
          <div className="label"><b>Кадри облич для 3D</b><span>Займають {status?.storage.frames_mb ?? '…'} МБ. Метрики й стенограма лишаються навіть без кадрів.</span></div>
        </div>
        <div className="setting">
          <div className="label"><b>Google Meet</b><span>Без розширення: на головній оберіть «Вікно дзвінка». З розширенням (тека <span className="mono">extension</span>, режим розробника Chrome) у Meet з'являється панель з іменами учасників.</span></div>
        </div>
      </section>

      <section className="section row" style={{ justifyContent: 'space-between' }}>
        <span className="faint small">FaceInsight {status?.version} · обробка лише на цьому комп'ютері</span>
        <button className="btn" onClick={() => setQuit(true)}><Power size={15} />Завершити роботу</button>
      </section>

      {quit && (
        <Modal title="Завершити роботу FaceInsight?" onClose={() => setQuit(false)} actions={<>
          <button className="btn ghost" onClick={() => setQuit(false)}>Скасувати</button>
          <button className="btn danger" onClick={() => { api.shutdown().finally(() => window.close()) }}>Завершити</button>
        </>}>Сервіс зупиниться. Збірка 3D-аватарів, що вже йде, продовжиться й підхопиться при наступному запуску.</Modal>
      )}
    </main>
  )
}
