import { Check, ChevronDown, Copy, FileText, LoaderCircle } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Citation, PolicyChunk, PolicyDocument, Turn } from '../types'
import { api } from '../services/api'
import { Brand } from './Brand'

function CitationCard({ citation, chunk }: { citation: Citation; chunk?: PolicyChunk }) {
  const { page_number: start, end_page: end } = citation
  const page = start == null ? 'Document text' : end != null && start !== end ? 'Pages ' + start + '–' + end : 'Page ' + start
  const metadata = chunk?.metadata
  const section = metadata?.heading_hierarchy?.at(-1) || metadata?.subheading || metadata?.main_heading
  return <details className="citation">
    <summary>
      <span className="citation-title"><FileText size={15} /><strong>{citation.filename}</strong><span className="citation-number">[{citation.number}]</span><ChevronDown size={16} className="citation-chevron" /></span>
      <span className="citation-meta">{page}{section ? ' · ' + section : ''}</span>
    </summary>
    <blockquote><strong className="block">Supporting information</strong>{citation.text}</blockquote>
  </details>
}

function CopyAnswer({ answer }: { answer: string }) {
  const [status, setStatus] = useState('')
  async function copy() {
    try {
      await navigator.clipboard.writeText(answer)
      setStatus('Copied')
    } catch {
      setStatus('Couldn’t copy')
    }
  }
  return <div className="answer-actions">
    <button className="icon" aria-label="Copy answer" onClick={() => void copy()}>
      {status === 'Copied' ? <Check size={16} /> : <Copy size={16} />}
    </button>
    {status && <span role="status">{status}</span>}
  </div>
}

interface Props {
  document?: PolicyDocument
  turns: Turn[]
  pending: boolean
  loading: boolean
  upload: () => void
  uploadDisabled: boolean
}

export function Conversation({ document, turns, pending, loading, upload, uploadDisabled }: Props) {
  const scroll = useRef<HTMLDivElement>(null)
  const [chunks, setChunks] = useState<PolicyChunk[]>([])
  const documentId = document?.document_id
  const hasCitations = turns.some(turn => turn.response?.citations.length)
  useEffect(() => {
    if (!documentId || !hasCitations) return
    const controller = new AbortController()
    api.chunks(documentId, controller.signal).then(result => setChunks(result.chunks)).catch(() => {
      // The answer already contains the excerpt and page range.
    })
    return () => controller.abort()
  }, [documentId, hasCitations])

  useEffect(() => {
    if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight
  }, [turns, pending])

  const byId = new Map(chunks.map(chunk => [chunk.chunk_id, chunk]))
  return <div ref={scroll} className="conversation" role="region" aria-label="Conversation" tabIndex={0}>
    {turns.length === 0 ? <div className="empty">
      <div className="empty-icon"><Brand size={29} /></div>
      <h1>{document ? 'Ask about this policy' : 'Ask about your policies'}</h1>
      <p>{document ? 'Ask a question about ' + document.filename + '.'
        : 'Upload a policy document to ask questions and see where the answers come from.'}</p>
      {!document && <button className="empty-upload" onClick={upload} disabled={uploadDisabled}>
        {loading ? 'Loading documents…' : 'Upload document'}
      </button>}
    </div> : <div className="thread">
      {turns.map((turn, index) => <section key={turn.id} className="turn" aria-label={'Question ' + (index + 1)}>
        <div className="question">{turn.question}</div>
        <div className="assistant">
          <div className="assistant-icon"><Brand size={22} /></div>
          <div className="assistant-content">
            {turn.response ? <>
              <div className="markdown">
                <Markdown remarkPlugins={[remarkGfm]} skipHtml components={{
                  table: ({ children }) => <div className="table-scroll" tabIndex={0} role="region" aria-label="Answer table"><table>{children}</table></div>,
                  img: ({ alt }) => <span>{alt}</span>,
                }}>{turn.response.answer}</Markdown>
              </div>
              {turn.response.citations.length > 0 && <h2 className="citation-meta font-semibold">Sources</h2>}
              {turn.response.citations.map(citation =>
                <CitationCard key={citation.number} citation={citation} chunk={byId.get(citation.chunk_id)} />)}
              <CopyAnswer answer={turn.response.answer} />
            </> : turn.error ? <p className="answer-error" role="alert">{turn.error}</p> : pending &&
              <p className="generating" role="status"><LoaderCircle size={17} className="animate-spin" />Finding your answer…</p>}
          </div>
        </div>
      </section>)}
    </div>}
  </div>
}

