import type { ChatResponse, PolicyChunk, PolicyDocument } from '../types'

const base = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')

const documentMessages: Record<string, string> = {
  'The uploaded file is empty.': 'This file is empty. Choose a different file.',
  'Upload a valid PDF.': 'We couldn’t open this PDF. Choose a different file.',
  'Upload an unencrypted PDF.': 'This PDF is protected. Upload an unlocked copy.',
  'Could not read this PDF. Upload a valid, unencrypted PDF.': 'We couldn’t open this PDF. Try an unlocked copy or a different file.',
  'Upload a UTF-8 text file.': 'We couldn’t read this text file. Try saving it as plain text and uploading it again.',
  'Save the text file as UTF-8 and upload it again.': 'We couldn’t read this text file. Try saving it as plain text and uploading it again.',
  'Could not read the upload. Try uploading the file again.': 'We couldn’t open this file. Try uploading it again.',
  'No extractable text found. Scanned PDFs need OCR first.': 'We couldn’t find readable text. If this is a scanned PDF, try a copy with selectable text.',
  'No indexable text found in the uploaded document.': 'We couldn’t find readable text in this document. Try a different file.',
}

async function request<T>(path: string, fallback: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(base + '/api' + path, options)
  } catch (error) {
    if (options?.signal?.aborted) throw error
    throw new Error('We couldn’t connect. Check your connection and try again.')
  }

  if (!response.ok) {
    if (response.status === 404) throw new Error('This document is no longer available. Try uploading it again.')
    if (response.status === 413) throw new Error('This file is too large. Choose a file up to 10 MB.')
    if (response.status === 415) throw new Error('Choose a PDF or TXT file.')
    if (response.status === 429) throw new Error('Too many requests right now. Wait a moment and try again.')
    if (response.status === 504) throw new Error('This took longer than expected. Try again.')
    if (response.status === 422 && path === '/documents/upload') {
      const detail: unknown = (await response.json().catch(() => null))?.detail
      if (typeof detail === 'string' && Object.hasOwn(documentMessages, detail)) {
        throw new Error(documentMessages[detail])
      }
    }
    throw new Error(fallback)
  }

  if (response.status === 204) return undefined as T
  try {
    return await response.json() as T
  } catch {
    throw new Error(fallback)
  }
}

export const api = {
  documents: (signal?: AbortSignal) => request<PolicyDocument[]>(
    '/documents', 'We couldn’t load your documents. Try again.', { signal },
  ),
  upload(file: File) {
    const body = new FormData()
    body.append('file', file)
    return request<PolicyDocument>(
      '/documents/upload', 'We couldn’t prepare this document. Try uploading it again.', { method: 'POST', body },
    )
  },
  remove: (id: string) => request<void>(
    '/documents/' + id, 'We couldn’t delete this document. Try again.', { method: 'DELETE' },
  ),
  chunks: (id: string, signal: AbortSignal) => request<{ chunks: PolicyChunk[] }>(
    '/documents/' + id + '/chunks', 'We couldn’t load supporting information.', { signal },
  ),
  ask: (id: string, question: string, signal: AbortSignal) => request<ChatResponse>(
    '/chat', 'We couldn’t answer your question. Try again.', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ document_id: id, question }),
      signal,
    },
  ),
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}
