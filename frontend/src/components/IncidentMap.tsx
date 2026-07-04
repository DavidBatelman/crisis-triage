import { useState, useEffect, useRef } from 'react'
import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from 'react-leaflet'
import { PRIORITY_COLORS, SHORT_LABELS } from '../types'
import type { Report, Incident } from '../types'
import 'leaflet/dist/leaflet.css'

function MapBoundsController() {
  const map = useMap()
  useEffect(() => {
    map.setMaxBounds([[-90, -180], [90, 180]])
    map.options.maxBoundsViscosity = 1.0
  }, [map])
  return null
}

interface FlashDot {
  id:        number   // report id
  latitude:  number
  longitude: number
  expiresAt: number
}

interface Props {
  paused:       boolean
  latestReport: Report | null
}

export default function IncidentMap({ paused, latestReport }: Props) {
  // Incidents we've actually seen come through the feed
  const [seenIncidents, setSeenIncidents] = useState<Map<number, Incident>>(new Map())
  const [flashDots, setFlashDots]         = useState<FlashDot[]>([])
  const prevReportId                      = useRef<number | null>(null)

  // When a new report arrives:
  // 1. If it has an incident_id + coordinates → fetch that incident and add to map permanently
  // 2. Flash a green dot at the location for 2.5s
  useEffect(() => {
    if (!latestReport || paused) return
    if (latestReport.id === prevReportId.current) return
    prevReportId.current = latestReport.id

    const lat = (latestReport as any).latitude
    const lon = (latestReport as any).longitude
    const incidentId = latestReport.incident_id

    if (!lat || !lon) return  // no coordinates, nothing to show

    // Flash green dot
    const dot: FlashDot = {
      id:        latestReport.id,
      latitude:  lat,
      longitude: lon,
      expiresAt: Date.now() + 2500,
    }
    setFlashDots(prev => [...prev, dot])
    setTimeout(() => {
      setFlashDots(prev => prev.filter(d => d.id !== dot.id))
    }, 2500)

    // Fetch and permanently add the incident if we haven't seen it yet
    if (incidentId && !seenIncidents.has(incidentId)) {
      fetch(`/api/incidents/${incidentId}`)
        .then(r => r.json())
        .then((incident: Incident) => {
          if (incident.latitude && incident.longitude) {
            setSeenIncidents(prev => new Map([...prev, [incident.id, incident]]))
          }
        })
        .catch(() => {})
    }
  }, [latestReport, paused, seenIncidents])

  const visibleIncidents = Array.from(seenIncidents.values())

  return (
    <div
      className="rounded-xl overflow-hidden relative"
      style={{ border: '1px solid #2a2d3e', height: '100%', minHeight: '400px' }}
    >
      {/* Header */}
      <div
        className="absolute top-0 left-0 right-0 z-[1000] px-4 py-2 flex items-center gap-3"
        style={{ backgroundColor: '#1e2130ee', backdropFilter: 'blur(4px)' }}
      >
        <span className="font-semibold text-sm" style={{ color: '#e2e8f0' }}>
          Incident Map
        </span>
        <span className="text-xs" style={{ color: '#8892a4' }}>
          {visibleIncidents.length} located incidents
        </span>
        <div className="flex gap-3 ml-auto items-center">
          <div className="flex items-center gap-1 mr-2">
            <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: '#22c55e' }} />
            <span className="text-xs" style={{ color: '#8892a4' }}>New report</span>
          </div>
          {(['critical','high','medium','low'] as const).map(p => (
            <div key={p} className="flex items-center gap-1">
              <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: PRIORITY_COLORS[p] }} />
              <span className="text-xs capitalize" style={{ color: '#8892a4' }}>{p}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Empty state */}
      {visibleIncidents.length === 0 && flashDots.length === 0 && (
        <div
          className="absolute inset-0 z-[999] flex items-center justify-center pointer-events-none"
          style={{ top: '40px' }}
        >
          <div
            className="text-center px-6 py-4 rounded-xl"
            style={{ backgroundColor: '#1e213099', backdropFilter: 'blur(4px)' }}
          >
            <p className="text-sm font-medium" style={{ color: '#8892a4' }}>
              {paused ? '⏸ Feed paused' : '⏳ Waiting for reports...'}
            </p>
            <p className="text-xs mt-1" style={{ color: '#4b5563' }}>
              Incidents will appear here as the feed arrives
            </p>
          </div>
        </div>
      )}

      <MapContainer
        center={[20, 0]}
        zoom={2}
        minZoom={2}
        maxZoom={10}
        worldCopyJump={false}
        style={{ height: '100%', width: '100%', backgroundColor: '#0f1117' }}
      >
        <MapBoundsController />
        <TileLayer
          url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
          attribution='&copy; <a href="https://carto.com/">CARTO</a>'
          noWrap={true}
        />

        {/* Permanent incident markers */}
        {visibleIncidents.map(incident => {
          const color  = PRIORITY_COLORS[incident.priority] ?? '#6b7280'
          const radius = Math.max(6, Math.min(20, incident.report_count / 2))
          return (
            <CircleMarker
              key={incident.id}
              center={[incident.latitude!, incident.longitude!]}
              radius={radius}
              pathOptions={{ fillColor: color, fillOpacity: 0.75, color, weight: 1.5 }}
            >
              <Popup>
                <div style={{ minWidth: '180px', fontFamily: 'system-ui' }}>
                  <p style={{ fontWeight: 600, marginBottom: 4, fontSize: 13 }}>
                    {incident.title || 'Incident'}
                  </p>
                  <p style={{ fontSize: 11, color: '#666', marginBottom: 4 }}>
                    {SHORT_LABELS[incident.dominant_label] ?? incident.dominant_label}
                  </p>
                  <div style={{ fontSize: 11, color: '#444' }}>
                    <div>📍 {incident.location_text}</div>
                    <div>📊 {incident.report_count} reports</div>
                    <div>⚡ Severity: {(incident.severity_score * 100).toFixed(0)}</div>
                    <div style={{
                      marginTop: 4,
                      color: PRIORITY_COLORS[incident.priority],
                      fontWeight: 600,
                      textTransform: 'capitalize',
                    }}>
                      {incident.priority} priority · {incident.status}
                    </div>
                  </div>
                </div>
              </Popup>
            </CircleMarker>
          )
        })}

        {/* Flashing green dots for incoming reports */}
        {flashDots.map(dot => (
          <CircleMarker
            key={`flash-${dot.id}`}
            center={[dot.latitude, dot.longitude]}
            radius={12}
            pathOptions={{ fillColor: '#22c55e', fillOpacity: 0.85, color: '#22c55e', weight: 2 }}
          />
        ))}
      </MapContainer>

      <div
        className="absolute bottom-0 left-0 right-0 z-[1000] px-4 py-1.5 text-center text-xs"
        style={{ backgroundColor: '#1e2130cc', color: '#8892a4' }}
      >
        Simulation — replaying historical HumAID crisis data (2016–2019) · Not for operational use
      </div>
    </div>
  )
}
