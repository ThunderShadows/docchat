import { useEffect, useState } from 'react'
import { ApiError, getStats, type Stats as StatsData } from '../api.ts'
import {
  MISSING,
  providerSummary,
  statCards,
  timingNote,
  timingRows,
  type StatCard,
} from '../stats.ts'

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
  const [reloads, setReloads] = useState(0)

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
      cancelled = true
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

      {stats && (
        <section className="timing-section" aria-label="Where the time goes">
          <h2>Where the time goes</h2>
          <p className="muted small">{timingNote(stats)}</p>
          <div className="table-scroll">
            <table className="timing-table">
              <thead>
                <tr>
                  <th scope="col">Stage</th>
                  <th scope="col">Answers (n)</th>
                  <th scope="col">Median</th>
                  <th scope="col">p95</th>
                  <th scope="col">Slowest</th>
                </tr>
              </thead>
              <tbody>
                {timingRows(stats).map((row) => (
                  <tr key={row.key}>
                    <th scope="row">{row.label}</th>
                    <td>{row.n}</td>
                    <td>{row.p50}</td>
                    <td>{row.p95}</td>
                    <td>{row.max}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">{providerSummary(stats)}</p>
        </section>
      )}
    </>
  )
}
