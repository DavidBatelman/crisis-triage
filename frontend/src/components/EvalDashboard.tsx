import { useEvalStats } from '../hooks/useApi'
import { SHORT_LABELS } from '../types'
import { BarChart2 } from 'lucide-react'

export default function EvalDashboard() {
  const { data, loading } = useEvalStats()

  if (loading) return (
    <div className="p-8 text-center text-sm" style={{ color: '#8892a4' }}>
      Loading eval stats...
    </div>
  )

  const bert = data.find(d => d.model_name.includes('DistilBERT'))
  const gpt  = data.find(d => d.model_name.includes('GPT'))

  const metricCard = (label: string, bertVal: string, gptVal: string, betterIsHigher = true) => {
    const bNum = parseFloat(bertVal)
    const gNum = parseFloat(gptVal)
    const bertWins = betterIsHigher ? bNum >= gNum : bNum <= gNum

    return (
      <div
        className="rounded-lg p-4"
        style={{ backgroundColor: '#252840', border: '1px solid #2a2d3e' }}
      >
        <p className="text-xs mb-3" style={{ color: '#8892a4' }}>{label}</p>
        <div className="flex justify-between items-end">
          <div>
            <p className="text-xs mb-1" style={{ color: '#8892a4' }}>DistilBERT</p>
            <p
              className="text-xl font-bold"
              style={{ color: bertWins ? '#10b981' : '#e2e8f0' }}
            >
              {bertVal}
            </p>
          </div>
          <div className="text-right">
            <p className="text-xs mb-1" style={{ color: '#8892a4' }}>GPT-4o-mini</p>
            <p
              className="text-xl font-bold"
              style={{ color: !bertWins ? '#10b981' : '#e2e8f0' }}
            >
              {gptVal}
            </p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div style={{ color: '#e2e8f0' }}>
      {/* Title */}
      <div className="flex items-center gap-2 mb-6">
        <BarChart2 size={20} color="#3b82f6" />
        <h2 className="text-lg font-semibold">Model Evaluation</h2>
        <span className="text-sm ml-2" style={{ color: '#8892a4' }}>
          DistilBERT (fine-tuned) vs GPT-4o-mini (prompted)
        </span>
      </div>

      {/* Summary cards */}
      <div className="grid grid-cols-3 gap-4 mb-8">
        {bert && gpt && <>
          {metricCard(
            'Macro-F1 Score (higher = better)',
            bert.macro_f1?.toFixed(4) ?? '—',
            gpt.macro_f1?.toFixed(4) ?? '—',
            true,
          )}
          {metricCard(
            'Avg Latency ms (lower = better)',
            bert.avg_latency_ms?.toFixed(1) ?? '—',
            gpt.avg_latency_ms?.toFixed(1) ?? '—',
            false,
          )}
          {metricCard(
            'Cost per 1k tweets (lower = better)',
            '$' + (bert.cost_per_1k?.toFixed(4) ?? '0.00'),
            '$' + (gpt.cost_per_1k?.toFixed(4) ?? '—'),
            false,
          )}
        </>}
      </div>

      {/* Calibration */}
      {bert?.ece !== null && (
        <div
          className="rounded-lg p-4 mb-6"
          style={{ backgroundColor: '#252840', border: '1px solid #2a2d3e' }}
        >
          <p className="text-sm font-medium mb-1">Calibration (ECE)</p>
          <p className="text-3xl font-bold" style={{ color: '#3b82f6' }}>
            {bert?.ece?.toFixed(4)}
          </p>
          <p className="text-xs mt-1" style={{ color: '#8892a4' }}>
            Expected Calibration Error — when the model says 80% confident, it's right ~
            {((1 - (bert?.ece ?? 0)) * 100).toFixed(0)}% of the time.
            Lower is better. 0.0 = perfect calibration.
          </p>
        </div>
      )}

      {/* Per-class F1 comparison */}
      {bert?.per_class_f1 && (
        <div>
          <p className="text-sm font-medium mb-3">Per-Class F1 — DistilBERT vs GPT-4o-mini</p>
          <div className="space-y-2">
            {Object.entries(bert.per_class_f1)
              .filter(([k]) => k !== 'accuracy' && k !== 'macro avg' && k !== 'weighted avg')
              .sort(([,a], [,b]) => b - a)
              .map(([label, f1]) => {
                const gptF1  = gpt?.per_class_f1?.[label] ?? 0
                const color  = f1 >= 0.8 ? '#10b981' : f1 >= 0.65 ? '#eab308' : '#ef4444'
                const short  = SHORT_LABELS[label] ?? label

                return (
                  <div key={label}>
                    <div className="flex justify-between text-xs mb-1">
                      <span style={{ color: '#cbd5e1' }}>{short}</span>
                      <div className="flex gap-3">
                        <span style={{ color }}>BERT: {f1.toFixed(3)}</span>
                        <span style={{ color: '#8892a4' }}>
                          GPT: {gptF1.toFixed(3)}
                        </span>
                      </div>
                    </div>
                    {/* BERT bar */}
                    <div
                      className="h-1.5 rounded-full mb-0.5"
                      style={{ backgroundColor: '#2a2d3e' }}
                    >
                      <div
                        className="h-1.5 rounded-full"
                        style={{ width: `${f1 * 100}%`, backgroundColor: color }}
                      />
                    </div>
                    {/* GPT bar */}
                    <div
                      className="h-1 rounded-full mb-2"
                      style={{ backgroundColor: '#2a2d3e' }}
                    >
                      <div
                        className="h-1 rounded-full opacity-50"
                        style={{ width: `${gptF1 * 100}%`, backgroundColor: '#8892a4' }}
                      />
                    </div>
                  </div>
                )
              })}
          </div>
          <p className="text-xs mt-3" style={{ color: '#8892a4' }}>
            Tested on 200-tweet stratified sample (20 per class).
            DistilBERT fine-tuned on 53,531 labeled HumAID tweets.
          </p>
        </div>
      )}
    </div>
  )
}
