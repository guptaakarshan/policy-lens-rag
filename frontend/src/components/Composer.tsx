import { ArrowUp, LoaderCircle, Paperclip } from 'lucide-react'
import { useState, type KeyboardEvent } from 'react'

interface Props {
  ready: boolean
  busy: boolean
  uploadDisabled: boolean
  upload: () => void
  ask: (question: string) => void
}

export function Composer({ ready, busy, uploadDisabled, upload, ask }: Props) {
  const [draft, setDraft] = useState('')
  function send() {
    const question = draft.trim()
    if (!question || busy || !ready) return
    ask(question)
    setDraft('')
  }
  function handleKeys(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      send()
    }
  }
  return <div className="composer-area">
    <form className="composer" onSubmit={event => { event.preventDefault(); send() }}>
      <textarea aria-label="Your question" placeholder={ready ? 'Ask about this policy…' : 'Choose a document to ask a question…'}
        rows={2} maxLength={4000} disabled={!ready} value={draft}
        onChange={event => setDraft(event.target.value)} onKeyDown={handleKeys} />
      <div className="composer-actions">
        <button type="button" className="icon" aria-label="Upload a document" onClick={upload} disabled={uploadDisabled}><Paperclip size={17} /></button>
        <button type="submit" className="send" aria-label="Send question" disabled={busy || !ready || !draft.trim()}>
          {busy ? <LoaderCircle className="animate-spin" size={18} /> : <ArrowUp size={18} />}
        </button>
      </div>
    </form>
    <p className="composer-note">Answers are based on your selected document.</p>
  </div>
}

