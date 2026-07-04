import { useState, useEffect, useRef } from 'react'
import { LABEL_COLORS, PRIORITY_COLORS, SHORT_LABELS } from '../types'
import type { Report, Incident } from '../types'
import { CheckCircle, Eye, ChevronDown, ChevronUp } from 'lucide-react'

const BASE = '/api'

async function fetchIncident(id: number): Promise<Incident | null> {
  try {
    const res = await fetch(`${BASE}/incidents/${id}`)
    if (!res.ok) return null
    return res.json()
  } catch { return null }
}

async function updateStatus(id: number, status: string) {
  await fetch(`${BASE}/incidents/${id}/status`, {
    method:  'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify({ status }),
  })
}

interface Props {
  latestReport: Report | null
  paused:       boolean
}

export default function IncidentQueue({ latestReport, paused }: Props) {
  // Start empty — incidents accumulate as the feed arrives
  const [incidents, setIncidents]   = useState<Map<number, Incident>>(new Map())
  const [newIds, setNewIds]         = useState<Set<number>>(new Set())
  const [expanded, setExpanded]     = useState<number | null>(null)
  const [filter, setFilter]         = useState<string>('all')
  const prevReportId                = useRef<number | null>(null)

  // When a new report arrives, fetch its incident and add to the queue
  useEffect(() => {
    if (!latestReport || paused) return
    if (latestReport.id === prevReportId.current) return
    prevReportId.current = latestReport.id

    const incidentId = latestReport.incident_id
    if (!incidentId) return

    fetchIncident(incidentId).then(incident => {
      if (!incident) return

      const isNew = !incidents.has(incident.id)
      setIncidents(prev => new Map([...prev, [incident.id, incident]]))

      // Highlight new incidents
      if (isNew) {
        setNewIds(prev => new Set([...prev, incident.id]))
        setTimeout(() => {
          setNewIds(prev => {
            const next = new Set(prev)
            next.delete(incident.id)
            return next
          })
        }, 3000)
      }
    })
  }, [latestReport, paused, incidents])

  const handleAcknowledge = async (id: number) => {
    await updateStatus(id, 'acknowledged')
    const updated = await fetchIncident(id)
    if (updated) setIncidents(prev => new Map([...prev, [id, updated]]))
  }

  const handleResolve = async (id: number) => {
    await updateStatus(id, 'resolved')
    const updated = await fetchIncident(id)
    if (updated) setIncidents(prev => new Map([...prev, [id, updated]]))
  }

  // Sort by severity descending
  const sorted = Array.from(incidents.values())
    .sort((a, b) => b.severity_score - a.severity_score)

  const filtered = filter === 'all'
    ? sorted
    : sorted.filter(i => i.priority === filter)

  return (
    <div
      className="rounded-xl flex flex-col"
      style={{ backgroundColor: '#1e2130', border: '1px solid #2a2d3e', height: '100%', minHeight: 0 }}
    >
      {/* Header */}
      <div
        className="px-4 py-3 border-b flex items-center gap-3 flex-wrap"
        style={{ borderColor: '#2a2d3e' }}
      >
        <span className="font-semibold text-sm" style={{ color: '#e2e8f0' }}>
          Priority Queue
        </span>
        <span className="text-xs" style={{ color: '#8892a4' }}>
          {sorted.length} incidents
        </span>

        <div className="flex gap-1 ml-auto">
          {['all', 'critical', 'high', 'medium'].map(p => (
            <button
              key={p}
              onClick={() => setFilter(p)}
              className="text-xs px-2 py-0.5 rounded-full capitalize"
              style={{
                backgroundColor: filter === p ? (PRIORITY_COLORS[p] ?? '#3b82f6') + '30' : '#252840',
                color:           filter === p ? (PRIORITY_COLORS[p] ?? '#3b82f6') : '#8892a4',
                border:          `1px solid ${filter === p ? (PRIORITY_COLORS[p] ?? '#3b82f6') + '60' : '#2a2d3e'}`,
              }}
            >
              {p}
            </button>
          ))}
        </div>
      </div>

      {/* List */}
      <div className="overflow-y-auto flex-1">
        {sorted.length === 0 && (
          <div className="p-6 text-center text-sm" style={{ color: '#8892a4' }}>
            {paused ? '⏸ Feed paused' : '⏳ Waiting for incidents...'}
            {!paused && (
              <p className="text-xs mt-2" style={{ color: '#4b5563' }}>
                Incidents will appear here as reports arrive
              </p>
            )}
          </div>
        )}

        {filtered.map(incident => {
          const priColor   = PRIORITY_COLORS[incident.priority] ?? '#6b7280'
          const labelColor = LABEL_COLORS[incident.dominant_label] ?? '#6b7280'
          const isOpen     = expanded === incident.id
          const isNew      = newIds.has(incident.id)

          return (
            <div
              key={incident.id}
              className="border-b transition-all duration-500"
              style={{
                borderColor:     '#2a2d3e',
                backgroundColor: isNew ? '#10b98108' : 'transparent',
                borderLeft:      isNew ? '2px solid #10b981' : '2px solid transparent',
              }}
            >
              <div
                className="px-4 py-3 cursor-pointer"
                style={{ backgroundColor: isOpen ? '#252840' : 'transparent' }}
                onClick={() => setExpanded(isOpen ? null : incident.id)}
              >
                <div className="flex items-start gap-3">
                  <div
                    className="w-2 h-2 rounded-full mt-1.5 shrink-0"
                    style={{ backgroundColor: priColor }}
                  />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <p className="text-sm font-medium truncate" style={{ color: '#e2e8f0' }}>
                        {incident.title || 'Untitled Incident'}
                      </p>
                      <span className="text-xs shrink-0" style={{ color: priColor }}>
                        {(incident.severity_score * 100).toFixed(0)}
                      </span>
                      {isNew && (
                        <span
                          className="text-xs px-1.5 py-0.5 rounded shrink-0"
                          style={{ backgroundColor: '#10b98120', color: '#10b981' }}
                        >
                          new
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-2 mt-1 flex-wrap">
                      <span
                        className="text-xs px-1.5 py-0.5 rounded"
                        style={{ backgroundColor: labelColor + '20', color: labelColor }}
                      >
                        {SHORT_LABELS[incident.dominant_label] ?? incident.dominant_label}
                      </span>
                      <span className="text-xs" style={{ color: '#8892a4' }}>
                        {incident.report_count} reports
                      </span>
                      {incident.location_text && (
                        <span className="text-xs" style={{ color: '#8892a4' }}>
                          📍 {incident.location_text}
                        </span>
                      )}
                      <span
                        className="text-xs ml-auto capitalize px-1.5 py-0.5 rounded"
                        style={{ backgroundColor: priColor + '15', color: priColor }}
                      >
                        {incident.priority}
                      </span>
                    </div>
                  </div>
                  {isOpen
                    ? <ChevronUp size={14} color="#8892a4" />
                    : <ChevronDown size={14} color="#8892a4" />
                  }
                </div>
              </div>

              {isOpen && (
                <div className="px-4 pb-3 flex gap-2" style={{ backgroundColor: '#252840' }}>
                  {incident.status === 'open' && (
                    <button
                      onClick={() => handleAcknowledge(incident.id)}
                      className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg"
                      style={{ backgroundColor: '#3b82f620', color: '#3b82f6', border: '1px solid #3b82f640' }}
                    >
                      <Eye size={12} /> Acknowledge
                    </button>
                  )}
                  {incident.status !== 'resolved' && (
                    <button
                      onClick={() => handleResolve(incident.id)}
                      className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg"
                      style={{ backgroundColor: '#10b98120', color: '#10b981', border: '1px solid #10b98140' }}
                    >
                      <CheckCircle size={12} /> Resolve
                    </button>
                  )}
                  <span className="text-xs ml-auto self-center capitalize" style={{ color: '#8892a4' }}>
                    Status: {incident.status}
                  </span>
                </div>
              )}
            </div>
          )
        })}
      </div>

      <div
        className="px-4 py-2 text-xs border-t"
        style={{ borderColor: '#2a2d3e', color: '#8892a4' }}
      >
        Sorted by severity · dispatcher acknowledges or resolves each incident
      </div>
    </div>
  )
}
