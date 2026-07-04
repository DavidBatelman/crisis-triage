import type { Report } from '../types'
import { LABEL_COLORS, SHORT_LABELS } from '../types'
import { Radio } from 'lucide-react'

interface Props {
  items:  Report[]
  paused: boolean
}

export default function LiveFeed({ items, paused }: Props) {
  return (
    <div
      className="rounded-xl flex flex-col"
      style={{
        backgroundColor: '#1e2130',
        border: '1px solid #2a2d3e',
        height: '100%',
        minHeight: 0,
      }}
    >
      {/* Header */}
      <div
        className="flex items-center gap-2 px-4 py-3 border-b"
        style={{ borderColor: '#2a2d3e' }}
      >
        <Radio size={16} color={paused ? '#6b7280' : '#10b981'} />
        <span className="font-semibold text-sm" style={{ color: '#e2e8f0' }}>
          Live Feed
        </span>
        <span
          className="ml-auto text-xs px-2 py-0.5 rounded-full"
          style={{
            backgroundColor: paused ? '#6b728020' : '#10b98120',
            color:           paused ? '#6b7280'   : '#10b981',
          }}
        >
          {paused ? 'PAUSED' : 'LIVE'}
        </span>
      </div>

      {/* Feed items */}
      <div className="overflow-y-auto flex-1">
        {items.length === 0 && (
          <div className="p-6 text-center text-sm" style={{ color: '#8892a4' }}>
            {paused ? 'Feed paused' : 'Waiting for feed...'}
          </div>
        )}
        {items.map((item, idx) => {
          const color = LABEL_COLORS[item.predicted_label] ?? '#6b7280'
          const short = SHORT_LABELS[item.predicted_label] ?? item.predicted_label
          const conf  = item.confidence ? Math.round(item.confidence * 100) : 0

          return (
            <div
              key={`${item.id}-${idx}`}
              className="px-4 py-3"
              style={{ borderBottom: '1px solid #2a2d3e' }}
            >
              <div className="flex items-center gap-2 mb-1">
                <span
                  className="text-xs font-medium px-2 py-0.5 rounded-full"
                  style={{ backgroundColor: color + '25', color }}
                >
                  {short}
                </span>
                <span className="text-xs ml-auto" style={{ color: '#8892a4' }}>
                  {conf}% conf
                </span>
              </div>
              <p className="text-xs leading-relaxed line-clamp-2" style={{ color: '#cbd5e1' }}>
                {item.tweet_text}
              </p>
              {item.location_text && (
                <p className="text-xs mt-1" style={{ color: '#8892a4' }}>
                  📍 {item.location_text}
                </p>
              )}
            </div>
          )
        })}
      </div>

      {/* Footer */}
      <div
        className="px-4 py-2 text-xs border-t"
        style={{ borderColor: '#2a2d3e', color: '#8892a4' }}
      >
        Replaying HumAID historical crisis data · {items.length} received
      </div>
    </div>
  )
}
