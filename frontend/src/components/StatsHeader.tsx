import { Activity, AlertTriangle, FileText, Target } from 'lucide-react'
import type { DashboardStats } from '../types'

interface Props { stats: DashboardStats }

export default function StatsHeader({ stats }: Props) {
  const cards = [
    {
      icon:  <FileText size={20} />,
      label: 'Total Reports',
      value: stats.total_reports.toLocaleString(),
      color: '#3b82f6',
    },
    {
      icon:  <AlertTriangle size={20} />,
      label: 'Open Incidents',
      value: stats.open_incidents.toLocaleString(),
      color: '#f97316',
    },
    {
      icon:  <Activity size={20} />,
      label: 'Avg Confidence',
      value: `${(stats.avg_confidence * 100).toFixed(1)}%`,
      color: '#10b981',
    },
    {
      icon:  <Target size={20} />,
      label: 'Critical',
      value: stats.critical_incidents.toLocaleString(),
      color: '#ef4444',
    },
  ]

  return (
    <div className="grid grid-cols-4 gap-4 mb-6">
      {cards.map((card) => (
        <div
          key={card.label}
          className="rounded-xl p-4 flex items-center gap-4"
          style={{ backgroundColor: '#1e2130', border: '1px solid #2a2d3e' }}
        >
          <div
            className="rounded-lg p-2"
            style={{ backgroundColor: card.color + '20', color: card.color }}
          >
            {card.icon}
          </div>
          <div>
            <p className="text-sm" style={{ color: '#8892a4' }}>{card.label}</p>
            <p className="text-2xl font-bold" style={{ color: '#e2e8f0' }}>{card.value}</p>
          </div>
        </div>
      ))}
    </div>
  )
}
