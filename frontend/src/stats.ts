/** Pure helpers for the Stats screen: how each number is shown and explained. */
import type { Stats, TimingKey } from './api.ts'

export const MISSING = '–'

function finite(value: number | null): value is number {
  return value !== null && Number.isFinite(value)
}

/** "2.4 s". Under 0.05 s it reads "< 0.1 s", so a fast answer is not "0.0 s". */
export function formatSeconds(ms: number | null): string {
  if (!finite(ms)) return MISSING
  if (ms < 50) return '< 0.1 s'
  return `${(ms / 1000).toFixed(1)} s`
}

/** A rate between 0 and 1 as a whole percent. null (no votes) is a dash, 0 is "0%". */
export function formatPercent(rate: number | null): string {
  if (!finite(rate)) return MISSING
  return `${Math.round(rate * 100)}%`
}

/** Two decimals, e.g. "0.71". */
export function formatScore(score: number | null): string {
  if (!finite(score)) return MISSING
  return score.toFixed(2)
}

export interface StatCard {
  key: string
  label: string
  value: string
  /** What the number counts, or why it is missing. */
  caption: string
}

export function statCards(stats: Stats): StatCard[] {
  const { count, median_latency_ms, thumbs_up_rate, avg_top_score } = stats
  return [
    {
      key: 'count',
      label: 'Questions asked',
      value: String(count),
      caption:
        count === 0
          ? 'no questions yet'
          : 'Every question, including those answered “I don’t know”.',
    },
    {
      key: 'latency',
      label: 'Median response time',
      value: formatSeconds(median_latency_ms),
      caption: finite(median_latency_ms)
        ? 'Middle time from asking to the end of the answer, over finished answers.'
        : 'no completed answers yet',
    },
    {
      key: 'thumbs',
      label: 'Thumbs-up rate',
      value: formatPercent(thumbs_up_rate),
      caption: finite(thumbs_up_rate)
        ? 'Share of rated answers that got a thumbs-up. Unrated answers are not counted.'
        : 'no votes yet',
    },
    {
      key: 'score',
      label: 'Average top match score',
      value: formatScore(avg_top_score),
      caption: finite(avg_top_score)
        ? 'Average best-match similarity. Answers of “I don’t know” are not counted.'
        : 'no data',
    },
  ]
}

export const TOO_SMALL = 'n too small'

/** "850 ms" under a second, "2.4 s" from a second. Stage times are small, so ms matter. */
export function formatDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return MISSING
  if (ms < 1000) return `${Math.round(ms)} ms`
  return `${(ms / 1000).toFixed(1)} s`
}

export interface TimingRow {
  key: TimingKey
  label: string
  n: string
  p50: string
  p95: string
  max: string
}

const TIMING_LABELS: [TimingKey, string][] = [
  ['latency', 'Whole answer'],
  ['ttft', 'First word (server)'],
  ['embed', 'Embed the question'],
  ['retrieve', 'Search the documents'],
  ['rerank', 'Rerank'],
  ['llm', 'Model answer'],
]

/** The rows of the "where the time goes" table; a missing or empty timing is dashes. */
export function timingRows(stats: Stats): TimingRow[] {
  return TIMING_LABELS.map(([key, label]) => {
    const timing = stats.timings?.[key]
    if (!timing || timing.n === 0) {
      return { key, label, n: '0', p50: MISSING, p95: MISSING, max: MISSING }
    }
    const p95 =
      timing.too_small || timing.p95_ms === null ? TOO_SMALL : formatDuration(timing.p95_ms)
    return {
      key,
      label,
      n: String(timing.n),
      p50: formatDuration(timing.p50_ms),
      p95,
      max: formatDuration(timing.max_ms),
    }
  })
}

export function timingNote(stats: Stats): string {
  const minimum = stats.min_samples ?? 20
  return (
    'Measured at the server, so the network and the browser are not included. ' +
    `The 95th percentile (p95) needs at least ${minimum} answers; with fewer it says “${TOO_SMALL}”. ` +
    'The max is always shown, because the slowest answers are the point.'
  )
}

/** Which model answered, and how often a question retried or fell back. */
export function providerSummary(stats: Stats): string {
  const llm = stats.llm
  if (!llm || llm.n === 0) return 'No model calls recorded yet.'
  const names = Object.entries(llm.answered_by)
    .map(([name, count]) => `${name} ${count}`)
    .join(', ')
  return (
    `Answered by ${names || 'an unknown provider'}. ` +
    `${llm.retried} retried a provider and ${llm.fell_back} fell back to the next one ` +
    `(over ${llm.n} answers).`
  )
}
