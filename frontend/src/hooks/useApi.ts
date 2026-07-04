import { useState, useEffect, useCallback } from 'react'
import type { DashboardStats, Incident, Report, EvalStat } from '../types'

const BASE = '/api'

async function apiFetch<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`)
  if (!res.ok) throw new Error(`API error: ${res.status}`)
  return res.json()
}

// ── Stats ──────────────────────────────────────────────────────────────────────
export function useStats(refreshMs = 10000) {
  const [data, setData]       = useState<DashboardStats | null>(null)
  const [loading, setLoading] = useState(true)

  const fetch_ = useCallback(async () => {
    try { setData(await apiFetch<DashboardStats>('/stats')) }
    catch {}
    finally { setLoading(false) }
  }, [])

  useEffect(() => {
    fetch_()
    const id = setInterval(fetch_, refreshMs)
    return () => clearInterval(id)
  }, [fetch_, refreshMs])

  return { data, loading }
}

// ── Incidents ──────────────────────────────────────────────────────────────────
export function useIncidents(limit = 50) {
  const [data, setData]       = useState<Incident[]>([])
  const [loading, setLoading] = useState(true)

  const fetch_ = useCallback(async () => {
    try { setData(await apiFetch<Incident[]>(`/incidents?limit=${limit}`)) }
    catch {}
    finally { setLoading(false) }
  }, [limit])

  useEffect(() => {
    fetch_()
    const id = setInterval(fetch_, 3000)
    return () => clearInterval(id)
  }, [fetch_])

  const acknowledge = useCallback(async (id: number) => {
    await fetch(`${BASE}/incidents/${id}/status`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: 'acknowledged' }),
    })
    fetch_()
  }, [fetch_])

  const resolve = useCallback(async (id: number) => {
    await fetch(`${BASE}/incidents/${id}/status`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: 'resolved' }),
    })
    fetch_()
  }, [fetch_])

  return { data, loading, acknowledge, resolve }
}

// ── Map incidents ──────────────────────────────────────────────────────────────
export function useMapIncidents() {
  const [data, setData] = useState<Incident[]>([])

  useEffect(() => {
    apiFetch<Incident[]>('/map/incidents').then(setData).catch(() => {})
    const id = setInterval(() => {
      apiFetch<Incident[]>('/map/incidents').then(setData).catch(() => {})
    }, 20000)
    return () => clearInterval(id)
  }, [])

  return data
}

// ── Live feed via SSE — now returns latestReport too ──────────────────────────
export function useLiveFeed(maxItems = 50) {
  const [items, setItems]           = useState<Report[]>([])
  const [latestReport, setLatest]   = useState<Report | null>(null)
  const [paused, setPaused]         = useState(false)

  useEffect(() => {
    const es = new EventSource('/api/feed/stream')

    es.onmessage = (e) => {
      try {
        const report: Report = JSON.parse(e.data)
        setItems(prev => [report, ...prev].slice(0, maxItems))
        setLatest(report)
      } catch {}
    }

    return () => es.close()
  }, [maxItems])

  const togglePause = useCallback(async () => {
    const endpoint = paused ? '/api/feed/resume' : '/api/feed/pause'
    await fetch(endpoint, { method: 'POST' })
    setPaused(p => !p)
  }, [paused])

  return { items, latestReport, paused, togglePause }
}

// ── Eval stats ─────────────────────────────────────────────────────────────────
export function useEvalStats() {
  const [data, setData]       = useState<EvalStat[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    apiFetch<EvalStat[]>('/eval')
      .then(setData)
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [])

  return { data, loading }
}
