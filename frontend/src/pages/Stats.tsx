import { useEffect, useState } from 'react'
import { ApiError, getStats, type Stats as StatsData } from '../api.ts'
import { MISSING, statCards, type StatCard } from '../stats.ts'

// Labels for the cards while there is nothing to show yet (loading or failed).
const PLACEHOLDER_LABELS = statCards({
  count: 0,
  median_latency_ms: null,
  avg_top_score: null,
  thumbs_up_rate: null,
}).map((card) => ({ key: card.key, label: card.label }))

export default function Stats() {
  const [stats, setStats] = useState<StatsData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null)
  const [reloads, setReloads] = useState(0) // bump to fetch the numbers again

  useEffect(() => {
    let cancelled = false
    getStats().then(
      (fresh) => {
        if (cancelled) return
        setStats(fresh)
        setError('')
        setUpdatedAt(new Date())
        setLoading(false)
      },
      (failure: unknown) => {
        if (cancelled) return
        setError(
          failure instanceof ApiError ? failure.message : 'Could not load the stats.',
        )
        setLoading(false)
      },
    )
    return () => {
      cancelled = true // a late answer must not overwrite newer state
    }
  }, [reloads])

  function refresh() {
    setLoading(true)
    setReloads((count) => count + 1)
  }

  const cards: StatCard[] = stats
    ? statCards(stats)
    : PLACEHOLDER_LABELS.map((card) => ({
        ...card,
        value: MISSING,
        caption: loading ? 'Loading…' : 'Not loaded',
      }))

  return (
    <>
      <div className="stats-head">
        <h1>Stats</h1>
        <div className="stats-actions">
          {updatedAt && (
            <span className="muted small">Updated {updatedAt.toLocaleTimeString()}</span>
          )}
          <button
            type="button"
            className="button button-outline"
            onClick={refresh}
            disabled={loading}
          >
            {loading ? 'Refreshing…' : 'Refresh'}
          </button>
        </div>
      </div>

      {error && (
        <p className="library-error stats-error" role="alert">
          {error}{' '}
          <button type="button" className="link-button" onClick={refresh}>
            Retry
          </button>
        </p>
      )}

      <div className="stat-grid" aria-busy={loading}>
        {cards.map((card) => (
          <section className="stat-card" key={card.key} aria-label={card.label}>
            <p className="stat-label">{card.label}</p>
            <p className="stat-value">{card.value}</p>
            <p className="muted small">{card.caption}</p>
          </section>
        ))}
      </div>
    </>
  )
}
