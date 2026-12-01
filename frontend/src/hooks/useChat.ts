import { useEffect, useRef, useState } from 'react'
import { api, errorMessage } from '../services/api'
import type { Turn } from '../types'

export function useChat() {
  const [threads, setThreads] = useState<Record<string, Turn[]>>({})
  const [pending, setPending] = useState<string | null>(null)
  const sequence = useRef(0)
  const inflight = useRef<{ id: string; controller: AbortController } | null>(null)

  useEffect(() => () => inflight.current?.controller.abort(), [])

  async function ask(id: string, question: string) {
    if (inflight.current) return
    const controller = new AbortController()
    const request = { id, controller }
    inflight.current = request
    setPending(id)
    const turnId = ++sequence.current
    setThreads(previous => ({ ...previous, [id]: [...(previous[id] ?? []), { id: turnId, question }] }))
    const update = (result: Pick<Turn, 'response' | 'error'>) => {
      if (controller.signal.aborted) return
      setThreads(previous => ({
        ...previous,
        [id]: previous[id]?.map(turn => turn.id === turnId ? { ...turn, ...result } : turn) ?? [],
      }))
    }
    try {
      update({ response: await api.ask(id, question, controller.signal) })
    } catch (error) {
      update({ error: errorMessage(error) })
    } finally {
      if (inflight.current === request) {
        inflight.current = null
        setPending(null)
      }
    }
  }

  function clear(id: string) {
    if (inflight.current?.id === id) {
      inflight.current.controller.abort()
      inflight.current = null
      setPending(null)
    }
    setThreads(previous => {
      const next = { ...previous }
      delete next[id]
      return next
    })
  }

  return { threads, pending, ask, clear }
}

