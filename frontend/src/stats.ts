/** Pure helpers for the Stats screen: how each number is shown and explained. */
import type { Stats } from './api.ts'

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
