export interface DashboardStats {
  total_reports:      number
  total_incidents:    number
  open_incidents:     number
  critical_incidents: number
  avg_confidence:     number
  top_label:          string
}

export interface Incident {
  id:             number
  title:          string
  dominant_label: string
  severity_score: number
  report_count:   number
  location_text:  string | null
  latitude:       number | null
  longitude:      number | null
  status:         'open' | 'acknowledged' | 'resolved'
  priority:       'low' | 'medium' | 'high' | 'critical'
  disaster_type:  string | null
  created_at:     string
  updated_at:     string
}

export interface Report {
  id:              number
  tweet_text:      string
  predicted_label: string
  true_label:      string | null
  confidence:      number
  location_text:   string | null
  incident_id:     number | null
  latitude:        number | null
  longitude:       number | null
  created_at:      string
}

export interface EvalStat {
  model_name:     string
  macro_f1:       number | null
  accuracy:       number | null
  ece:            number | null
  avg_latency_ms: number | null
  cost_per_1k:    number | null
  per_class_f1:   Record<string, number> | null
  created_at:     string
}

// Label → colour mapping used across all components
export const LABEL_COLORS: Record<string, string> = {
  injured_or_dead_people:                 '#ef4444',  // red
  requests_or_urgent_needs:               '#f97316',  // orange
  missing_or_found_people:                '#eab308',  // yellow
  displaced_people_and_evacuations:       '#8b5cf6',  // purple
  infrastructure_and_utility_damage:      '#3b82f6',  // blue
  rescue_volunteering_or_donation_effort: '#10b981',  // green
  caution_and_advice:                     '#06b6d4',  // cyan
  other_relevant_information:             '#6b7280',  // gray
  sympathy_and_support:                   '#ec4899',  // pink
  not_humanitarian:                       '#374151',  // dark gray
}

export const PRIORITY_COLORS: Record<string, string> = {
  critical: '#ef4444',
  high:     '#f97316',
  medium:   '#eab308',
  low:      '#6b7280',
}

export const SHORT_LABELS: Record<string, string> = {
  injured_or_dead_people:                 'Injured/Dead',
  requests_or_urgent_needs:               'Urgent Needs',
  missing_or_found_people:                'Missing People',
  displaced_people_and_evacuations:       'Displaced',
  infrastructure_and_utility_damage:      'Infrastructure',
  rescue_volunteering_or_donation_effort: 'Rescue/Volunteer',
  caution_and_advice:                     'Caution',
  other_relevant_information:             'Other Info',
  sympathy_and_support:                   'Sympathy',
  not_humanitarian:                       'Not Humanitarian',
}
