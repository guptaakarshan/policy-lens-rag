import { FileText, LoaderCircle, Menu, Moon, MoreHorizontal, PanelLeftClose, Plus, Sun, Trash2, Upload, X } from 'lucide-react'
import { useId, useState, type RefObject } from 'react'
import type { useDocuments } from '../hooks/useDocuments'
import type { PolicyDocument } from '../types'
import { Brand } from './Brand'

interface Props {
  data: ReturnType<typeof useDocuments>
  input: RefObject<HTMLInputElement | null>
  panel: RefObject<HTMLElement | null>
  mobile: boolean
  dark: boolean
  theme: () => void
  close: () => void
  onNew: () => void
  onSelect: (id: string) => void
  onUpload: (file: File) => Promise<void>
  onRemove: (document: PolicyDocument) => Promise<void>
}

export function Sidebar({ data, input, panel, mobile, dark, theme, close, onNew, onSelect, onUpload, onRemove }: Props) {
  const [dragging, setDragging] = useState(false)
  const [menu, setMenu] = useState<string | null>(null)
  const title = useId()
  const disabled = data.loading || Boolean(data.uploading || data.deleting)
  const openPicker = () => input.current?.click()

  return (
    <aside ref={panel} tabIndex={-1} className="sidebar" aria-label="Document sidebar"
      role={mobile ? 'dialog' : undefined} aria-modal={mobile || undefined} aria-labelledby={mobile ? title : undefined}>
      <div className="brand">
        <Brand size={24} /><span id={title}>PolicyLens</span>
        <button className="icon sidebar-close" aria-label="Close sidebar" onClick={close}><X size={19} /></button>
      </div>
      <button className="new-chat" onClick={onNew} disabled={!data.selectedId}><Plus size={18} />New chat</button>

      <div className="documents">
        <div className="section-label">
          <h2>Documents</h2>
          <button className="icon" aria-label="Add document" onClick={openPicker} disabled={disabled}><Plus size={17} /></button>
        </div>
        <button className={'dropzone' + (dragging ? ' dragging' : '')} onClick={openPicker} disabled={disabled}
          onDragOver={event => { event.preventDefault(); setDragging(!disabled) }}
          onDragLeave={() => setDragging(false)}
          onDrop={event => {
            event.preventDefault()
            setDragging(false)
            const file = event.dataTransfer.files[0]
            if (file && !disabled) void onUpload(file)
          }}>
          {data.uploading ? <LoaderCircle size={21} className="animate-spin" /> : <Upload size={21} />}
          <span>{data.uploading ? 'Preparing your document…' : 'Upload document'}</span>
          <small>{data.uploading || 'PDF or TXT'}</small>
        </button>
        {data.error && <div className="sidebar-error" role="alert">
          <span>{data.error}</span>
          {!data.documents.length && !data.loading && <button onClick={() => void data.load()}>Try again</button>}
        </div>}
        {data.loading && <p className="list-status" role="status">Loading documents…</p>}
        <ul className="document-list">
          {data.documents.map(document => {
            const id = document.document_id
            const active = id === data.selectedId
            const format = document.filename.split('.').at(-1)?.toUpperCase()
            return <li key={id} className={active ? 'active' : ''}>
              <button className="document-select" aria-current={active ? 'true' : undefined} title={document.filename}
                onClick={() => { setMenu(null); onSelect(id) }}>
                <FileText size={16} className="shrink-0" />
                <span className="min-w-0">
                  <strong>{document.filename}</strong>
                  <small>{data.deleting === id ? 'Deleting…' : format + ' · Ready to use'}</small>
                </span>
              </button>
              <button className="icon document-menu" aria-label={'Options for ' + document.filename}
                aria-expanded={menu === id} disabled={disabled} onClick={() => setMenu(menu === id ? null : id)}>
                <MoreHorizontal size={17} />
              </button>
              {menu === id && <div className="document-actions">
                <button onClick={() => { setMenu(null); void onRemove(document) }}><Trash2 size={15} />Delete document</button>
              </div>}
            </li>
          })}
        </ul>
      </div>
      <div className="sidebar-footer">
        <button className="appearance" onClick={theme} aria-pressed={dark} title={dark ? 'Switch to light mode' : 'Switch to dark mode'}>
          {dark ? <Sun size={17} /> : <Moon size={17} />}<span>Appearance</span><small>{dark ? 'Dark' : 'Light'}</small>
        </button>
        <button className="icon sidebar-collapse" aria-label="Collapse sidebar" onClick={close}><PanelLeftClose size={17} /></button>
      </div>
    </aside>
  )
}

export function SidebarToggle({ open, button }: { open: () => void; button: RefObject<HTMLButtonElement | null> }) {
  return <button ref={button} className="icon" aria-label="Open sidebar" onClick={open}>
    <Menu size={21} />
  </button>
}

