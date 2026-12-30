import { describe, expect, it } from 'vitest'
import type { Stats } from './api.ts'
import {
  MISSING,
  TOO_SMALL,
  formatDuration,
  formatPercent,
  formatScore,
  formatSeconds,
  providerSummary,
  statCards,
  timingNote,
  timingRows,
} from './stats.ts'

const EMPTY: Stats = {
  count: 0,
  median_latency_ms: null,
  avg_top_score: null,
  thumbs_up_rate: null,
}

describe('formatSeconds', () => {
  it('shows seconds with one decimal', () => {
    expect(formatSeconds(2400)).toBe('2.4 s')
    expect(formatSeconds(5500)).toBe('5.5 s')
    expect(formatSeconds(12000)).toBe('12.0 s')
  })

  it('rounds to the nearest tenth', () => {
    expect(formatSeconds(2449)).toBe('2.4 s')
    expect(formatSeconds(2460)).toBe('2.5 s')
  })

  it('shows a very fast answer as "< 0.1 s", not "0.0 s"', () => {
    expect(formatSeconds(0)).toBe('< 0.1 s')
    expect(formatSeconds(15)).toBe('< 0.1 s')
    expect(formatSeconds(49)).toBe('< 0.1 s')
    expect(formatSeconds(50)).toBe('0.1 s')
  })

  it('shows a dash for no data', () => {
    expect(formatSeconds(null)).toBe(MISSING)
    expect(formatSeconds(Number.NaN)).toBe(MISSING)
    expect(formatSeconds(Number.POSITIVE_INFINITY)).toBe(MISSING)
  })
})

describe('formatPercent', () => {
  it('rounds a rate to a whole percent', () => {
    expect(formatPercent(0.86)).toBe('86%')
    expect(formatPercent(0.8571)).toBe('86%')
    expect(formatPercent(0.5)).toBe('50%')
    expect(formatPercent(1)).toBe('100%')
  })

  it('keeps a real 0 as "0%" but shows no votes (null) as a dash', () => {
    expect(formatPercent(0)).toBe('0%')
    expect(formatPercent(null)).toBe(MISSING)
    expect(formatPercent(Number.NaN)).toBe(MISSING)
  })
})

describe('formatScore', () => {
  it('shows two decimals', () => {
    expect(formatScore(0.71)).toBe('0.71')
    expect(formatScore(1)).toBe('1.00')
    expect(formatScore(0.7149)).toBe('0.71')
    expect(formatScore(0.0)).toBe('0.00')
  })

  it('shows a dash for no data', () => {
    expect(formatScore(null)).toBe(MISSING)
    expect(formatScore(Number.NaN)).toBe(MISSING)
  })
})

describe('statCards', () => {
  it('has the four cards in the wireframe order', () => {
    expect(statCards(EMPTY).map((card) => card.label)).toEqual([
      'Questions asked',
      'Median response time',
      'Thumbs-up rate',
      'Average top match score',
    ])
  })

  it('shows dashes with a reason on an empty database, never NaN or 0%', () => {
    const cards = statCards(EMPTY)

    expect(cards.map((card) => card.value)).toEqual(['0', MISSING, MISSING, MISSING])
    expect(cards.map((card) => card.caption)).toEqual([
      'no questions yet',
      'no completed answers yet',
      'no votes yet',
      'no data',
    ])
    expect(cards.some((card) => /NaN/.test(card.value + card.caption))).toBe(false)
  })

  it('formats real numbers and says what is counted', () => {
    const cards = statCards({
      count: 128,
      median_latency_ms: 2400,
      thumbs_up_rate: 0.86,
      avg_top_score: 0.71,
    })

    expect(cards.map((card) => card.value)).toEqual(['128', '2.4 s', '86%', '0.71'])
    expect(cards[2].caption).toMatch(/rated answers/)
    expect(cards[2].caption).toMatch(/Unrated answers are not counted/)
    expect(cards[3].caption).toMatch(/“I don’t know” are not counted/)
  })

  it('shows "0%" when every rated answer got a thumbs-down', () => {
    const cards = statCards({ ...EMPTY, count: 3, thumbs_up_rate: 0 })

    expect(cards[2].value).toBe('0%')
    expect(cards[2].caption).not.toBe('no votes yet')
  })

  it('shows no thumbs-up rate when questions exist but none was rated', () => {
    const cards = statCards({ ...EMPTY, count: 5, median_latency_ms: 1000 })

    expect(cards[0].value).toBe('5')
    expect(cards[2]).toMatchObject({ value: MISSING, caption: 'no votes yet' })
  })
})

describe('formatDuration', () => {
  it('shows milliseconds under a second and seconds from a second', () => {
    expect(formatDuration(12)).toBe('12 ms')
    expect(formatDuration(849.6)).toBe('850 ms')
    expect(formatDuration(1000)).toBe('1.0 s')
    expect(formatDuration(8613)).toBe('8.6 s')
  })

  it('shows a dash for no data', () => {
    expect(formatDuration(null)).toBe(MISSING)
    expect(formatDuration(undefined)).toBe(MISSING)
    expect(formatDuration(Number.NaN)).toBe(MISSING)
  })
})

describe('timingRows', () => {
  const big = { n: 40, p50_ms: 800, p95_ms: 2400, max_ms: 8613, too_small: false }
  const small = { n: 12, p50_ms: 650, p95_ms: null, max_ms: 1200, too_small: true }

  it('has one row per stage, in reading order', () => {
    expect(timingRows(EMPTY).map((row) => row.label)).toEqual([
      'Whole answer',
      'First word (server)',
      'Embed the question',
      'Search the documents',
      'Rerank',
      'Model answer',
    ])
  })

  it('shows dashes and n = 0 when the server sent no timings (an older server)', () => {
    for (const row of timingRows(EMPTY)) {
      expect(row).toMatchObject({ n: '0', p50: MISSING, p95: MISSING, max: MISSING })
    }
  })

  it('shows n next to the percentiles and the slowest answer', () => {
    const [whole] = timingRows({ ...EMPTY, timings: { latency: big } })

    expect(whole).toMatchObject({ n: '40', p50: '800 ms', p95: '2.4 s', max: '8.6 s' })
  })

  it('says "n too small" in place of a p95 under the minimum, and still shows the max', () => {
    const [, first] = timingRows({ ...EMPTY, timings: { ttft: small } })

    expect(first).toMatchObject({ n: '12', p50: '650 ms', p95: TOO_SMALL, max: '1.2 s' })
  })

  it('treats a stage that never ran as dashes, not zero', () => {
    const empty = { n: 0, p50_ms: null, p95_ms: null, max_ms: null, too_small: true }
    const rerank = timingRows({ ...EMPTY, timings: { rerank: empty } })[4]

    expect(rerank).toMatchObject({ n: '0', p50: MISSING, p95: MISSING, max: MISSING })
  })
})

describe('timingNote and providerSummary', () => {
  it('says the timing is measured at the server and gives the minimum', () => {
    expect(timingNote({ ...EMPTY, min_samples: 20 })).toMatch(/Measured at the server/)
    expect(timingNote({ ...EMPTY, min_samples: 20 })).toMatch(/at least 20 answers/)
    expect(timingNote(EMPTY)).toMatch(/at least 20 answers/)
  })

  it('says when no model call is recorded', () => {
    expect(providerSummary(EMPTY)).toBe('No model calls recorded yet.')
    expect(
      providerSummary({ ...EMPTY, llm: { n: 0, answered_by: {}, retried: 0, fell_back: 0 } }),
    ).toBe('No model calls recorded yet.')
  })

  it('names the providers and counts retries and fallbacks', () => {
    const text = providerSummary({
      ...EMPTY,
      llm: { n: 43, answered_by: { grok: 40, gemini: 3 }, retried: 5, fell_back: 2 },
    })

    expect(text).toBe(
      'Answered by grok 40, gemini 3. 5 retried a provider and 2 fell back to the next one (over 43 answers).',
    )
  })
})
