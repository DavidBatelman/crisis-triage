import { useState } from 'react'
import { useStats } from './hooks/useApi'
import { useLiveFeed } from './hooks/useApi'
import StatsHeader   from './components/StatsHeader'
import LiveFeed      from './components/LiveFeed'
import IncidentQueue from './components/IncidentQueue'
import IncidentMap   from './components/IncidentMap'
import EvalDashboard from './components/EvalDashboard'
import { Shield, BarChart2, Map, Play, Pause } from 'lucide-react'

type Tab = 'dashboard' | 'eval'

export default function App() {
  const { data: stats, loading }            = useStats()
  const { items, latestReport, paused, togglePause } = useLiveFeed(60)
  const [tab, setTab]                       = useState<Tab>('dashboard')

  return (
    <div className="min-h-screen" style={{ backgroundColor: '#0f1117', color: '#e2e8f0' }}>

      {/* Top nav */}
      <header
        className="px-6 py-3 flex items-center gap-4 border-b"
        style={{ backgroundColor: '#1e2130', borderColor: '#2a2d3e' }}
      >
        <div className="flex items-center gap-2">
          <Shield size={20} color="#ef4444" />
          <span className="font-bold text-base" style={{ color: '#e2e8f0' }}>
            Crisis Triage
          </span>
          <span
            className="text-xs px-2 py-0.5 rounded"
            style={{ backgroundColor: '#ef444420', color: '#ef4444' }}
          >
            RESEARCH PROTOTYPE
          </span>
        </div>

        {/* Tabs */}
        <nav className="flex gap-1 ml-6">
          {([
            ['dashboard', <Map size={14} />,      'Dashboard'],
            ['eval',      <BarChart2 size={14} />, 'Model Eval'],
          ] as const).map(([id, icon, label]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm transition-colors"
              style={{
                backgroundColor: tab === id ? '#3b82f620' : 'transparent',
                color:           tab === id ? '#3b82f6'   : '#8892a4',
              }}
            >
              {icon} {label}
            </button>
          ))}
        </nav>

        {/* Play / Pause button */}
        <button
          onClick={togglePause}
          className="flex items-center gap-2 px-4 py-1.5 rounded-lg text-sm font-medium transition-colors ml-4"
          style={{
            backgroundColor: paused ? '#10b98120' : '#ef444420',
            color:           paused ? '#10b981'   : '#ef4444',
            border:          `1px solid ${paused ? '#10b98140' : '#ef444440'}`,
          }}
        >
          {paused
            ? <><Play  size={14} /> Resume Feed</>
            : <><Pause size={14} /> Pause Feed</>
          }
        </button>

        {/* Feed status indicator */}
        <div className="flex items-center gap-1.5">
          <div
            className="w-2 h-2 rounded-full"
            style={{
              backgroundColor: paused ? '#6b7280' : '#10b981',
              boxShadow:       paused ? 'none' : '0 0 6px #10b981',
            }}
          />
          <span className="text-xs" style={{ color: '#8892a4' }}>
            {paused ? 'Paused' : 'Live'}
          </span>
        </div>

        <div className="ml-auto text-xs" style={{ color: '#8892a4' }}>
          Simulation · HumAID dataset (2016–2019) · Not for operational use
        </div>
      </header>

      {/* Main content */}
      <main className="p-6">
        {tab === 'dashboard' && (
          <>
            {/* Stats */}
            {stats && !loading && <StatsHeader stats={stats} />}
            {loading && (
              <div className="grid grid-cols-4 gap-4 mb-6">
                {[0,1,2,3].map(i => (
                  <div key={i} className="rounded-xl h-20 animate-pulse"
                    style={{ backgroundColor: '#1e2130' }} />
                ))}
              </div>
            )}

            {/* Map */}
            <div className="mb-4" style={{ height: '420px' }}>
              <IncidentMap paused={paused} latestReport={latestReport} />
            </div>

            {/* Bottom row */}
            <div
              className="grid gap-4"
              style={{ gridTemplateColumns: '1fr 1.5fr', height: '480px' }}
            >
              <LiveFeed items={items} paused={paused} />
              <IncidentQueue latestReport={latestReport} paused={paused} />
            </div>
          </>
        )}

        {tab === 'eval' && (
          <div
            className="rounded-xl p-6 max-w-4xl mx-auto"
            style={{ backgroundColor: '#1e2130', border: '1px solid #2a2d3e' }}
          >
            <EvalDashboard />
          </div>
        )}
      </main>
    </div>
  )
}
