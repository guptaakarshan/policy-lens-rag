import { FileText } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Composer } from '../components/Composer'
import { Conversation } from '../components/Conversation'
import { Sidebar, SidebarToggle } from '../components/Sidebar'
import { useChat } from '../hooks/useChat'
import { useDocuments } from '../hooks/useDocuments'
import type { Turn } from '../types'

const emptyTurns: Turn[] = []
const media = '(max-width: 700px)'

export default function Workspace() {
  const data = useDocuments()
  const chat = useChat()
  const [mobile, setMobile] = useState(() => matchMedia(media).matches)
  const [drawer, setDrawer] = useState(false)
  const [collapsed, setCollapsed] = useState(false)
  const [dark, setDark] = useState(() => localStorage.getItem('policylens-theme') === 'dark')
  const [session, setSession] = useState(0)
  const input = useRef<HTMLInputElement>(null)
  const panel = useRef<HTMLElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const active = data.documents.find(doc => doc.document_id === data.selectedId)
  const id = active?.document_id
  const sidebarVisible = mobile ? drawer : !collapsed
  const uploadDisabled = data.loading || Boolean(data.uploading || data.deleting)

  useEffect(() => {
    const query = matchMedia(media)
    const sync = () => { setMobile(query.matches); setDrawer(false) }
    query.addEventListener('change', sync)
    return () => query.removeEventListener('change', sync)
  }, [])

  useEffect(() => {
    localStorage.setItem('policylens-theme', dark ? 'dark' : 'light')
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])

  useEffect(() => {
    if (mobile && drawer) panel.current?.focus()
  }, [mobile, drawer])

  function closeSidebar() {
    if (mobile) setDrawer(false)
    else setCollapsed(true)
    requestAnimationFrame(() => toggle.current?.focus())
  }

  return <div className="shell" onKeyDown={event => {
    if (event.key === 'Escape' && mobile && drawer) closeSidebar()
  }}>
    <input ref={input} type="file" accept=".pdf,.txt" hidden onChange={event => {
      const file = event.target.files?.[0]
      event.target.value = ''
      if (file) void data.upload(file).then(success => { if (success && mobile && drawer) closeSidebar() })
    }} />
    {mobile && drawer && <div className="drawer-scrim" aria-hidden="true" onClick={closeSidebar} />}
    {sidebarVisible && <Sidebar data={data} input={input} panel={panel} mobile={mobile} dark={dark}
      theme={() => setDark(value => !value)} close={closeSidebar}
      onNew={() => {
        if (!id) return
        chat.clear(id)
        setSession(value => value + 1)
        if (mobile) closeSidebar()
      }}
      onSelect={documentId => { data.select(documentId); if (mobile) closeSidebar() }}
      onUpload={async file => { if (await data.upload(file) && mobile && drawer) closeSidebar() }}
      onRemove={async document => { if (await data.remove(document)) chat.clear(document.document_id) }}
    />}

    <main className="workspace" inert={mobile && drawer}>
      <header className="workspace-header">
        {!sidebarVisible && <SidebarToggle button={toggle} open={() => mobile ? setDrawer(true) : setCollapsed(false)} />}
        <FileText size={17} className="header-document shrink-0" />
        <span title={active?.filename}>{active?.filename ?? 'Policy documents'}</span>
      </header>
      {!sidebarVisible && data.error && <div className="sidebar-error workspace-alert" role="alert">
        <span>{data.error}</span>
        {!data.documents.length && !data.loading && <button onClick={() => void data.load()}>Try again</button>}
      </div>}
      {!sidebarVisible && data.uploading && <p className="list-status workspace-alert" role="status">Preparing your document… {data.uploading}</p>}
      <Conversation key={id ?? 'none'} document={active} turns={(id && chat.threads[id]) || emptyTurns}
        pending={Boolean(id && chat.pending === id)} loading={data.loading} upload={() => input.current?.click()} uploadDisabled={uploadDisabled} />
      <Composer key={(id ?? 'none') + session} ready={Boolean(id && data.deleting !== id)}
        busy={Boolean(chat.pending)} uploadDisabled={uploadDisabled} upload={() => input.current?.click()}
        ask={question => { if (id) void chat.ask(id, question) }} />
    </main>
  </div>
}

