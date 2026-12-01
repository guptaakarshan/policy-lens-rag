import { useCallback, useEffect, useRef, useState } from 'react'
import { api, errorMessage } from '../services/api'
import type { PolicyDocument } from '../types'

export function useDocuments() {
  const [documents, setDocuments] = useState<PolicyDocument[]>([])
  const [selectedId, select] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [uploading, setUploading] = useState('')
  const [deleting, setDeleting] = useState<string | null>(null)
  const mutation = useRef(false)

  const load = useCallback(async (signal?: AbortSignal) => {
    setLoading(true)
    setError('')
    try {
      const list = await api.documents(signal)
      setDocuments(list)
      select(id => list.some(doc => doc.document_id === id) ? id : list[0]?.document_id ?? null)
    } catch (error) {
      if (!signal?.aborted) setError(errorMessage(error))
    } finally {
      if (!signal?.aborted) setLoading(false)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void load(controller.signal)
    return () => controller.abort()
  }, [load])

  async function upload(file: File) {
    if (mutation.current || loading) return false
    setError('')
    const validationMessage = !/\.(pdf|txt)$/i.test(file.name) ? 'Choose a PDF or TXT file.'
      : !file.size ? 'This file is empty. Choose a different file.'
      : file.size > 10 * 1024 * 1024 ? 'This file is too large. Choose a file up to 10 MB.' : ''
    if (validationMessage) {
      setError(validationMessage)
      return false
    }
    mutation.current = true
    setUploading(file.name)
    try {
      const document = await api.upload(file)
      setDocuments(list => [...list, document])
      select(document.document_id)
      return true
    } catch (error) {
      setError(errorMessage(error))
      return false
    } finally {
      setUploading('')
      mutation.current = false
    }
  }

  async function remove(document: PolicyDocument) {
    if (mutation.current || !window.confirm('Delete ' + document.filename + '?')) return false
    const id = document.document_id
    mutation.current = true
    setDeleting(id)
    setError('')
    try {
      await api.remove(id)
      const next = documents.filter(doc => doc.document_id !== id)
      setDocuments(next)
      select(current => current === id ? next[0]?.document_id ?? null : current)
      return true
    } catch (error) {
      setError(errorMessage(error))
      return false
    } finally {
      setDeleting(null)
      mutation.current = false
    }
  }

  return { documents, selectedId, select, loading, error, uploading, deleting, load, upload, remove }
}

