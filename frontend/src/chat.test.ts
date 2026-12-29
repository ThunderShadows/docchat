import { describe, expect, it } from 'vitest'
import type { AskEvent, Source } from './api.ts'
import {
  INTERRUPTED_MESSAGE,
  chatReducer,
  isNoAnswer,
  isRunning,
  splitCitations,
  type ChatAction,
  type ChatMessage,
} from './chat.ts'

function source(id: number): Source {
  return { id, filename: 'a.pdf', page: id, text: `text ${id}`, score: 0.9 }
}

function run(actions: ChatAction[]): ChatMessage[] {
  return actions.reduce(chatReducer, [] as ChatMessage[])
}

const ask: ChatAction = { type: 'ask', id: 1, question: 'Q?' }
const ev = (event: AskEvent): ChatAction => ({ type: 'event', id: 1, event })

describe('splitCitations', () => {
  it('turns known [n] markers into citations and keeps the text around them', () => {
    expect(splitCitations('Return in 30 days [1]. Refunds take 5 days [2].', [1, 2])).toEqual([
      { type: 'text', text: 'Return in 30 days ' },
      { type: 'cite', n: 1 },
      { type: 'text', text: '. Refunds take 5 days ' },
      { type: 'cite', n: 2 },
      { type: 'text', text: '.' },
    ])
  })

  it('leaves a marker with no matching source as plain text', () => {
    expect(splitCitations('See [7] and [1].', [1, 2, 3])).toEqual([
      { type: 'text', text: 'See [7] and ' },
      { type: 'cite', n: 1 },
      { type: 'text', text: '.' },
    ])
  })

  it('handles text without markers, empty text and adjacent markers', () => {
    expect(splitCitations('plain', [1])).toEqual([{ type: 'text', text: 'plain' }])
    expect(splitCitations('', [1])).toEqual([])
    expect(splitCitations('[1][2]', [1, 2])).toEqual([
      { type: 'cite', n: 1 },
      { type: 'cite', n: 2 },
    ])
  })

  it('ignores things that only look like markers', () => {
    expect(splitCitations('[a] [1.5] [] [1', [1])).toEqual([
      { type: 'text', text: '[a] [1.5] [] [1' },
    ])
    expect(splitCitations('no sources [1]', [])).toEqual([
      { type: 'text', text: 'no sources [1]' },
    ])
  })
})

describe('chatReducer', () => {
  it('builds an answer from sources, tokens and done', () => {
    const [m] = run([
      ask,
      ev({ type: 'sources', sources: [source(1)] }),
      ev({ type: 'token', token: 'Hi ' }),
      ev({ type: 'token', token: 'there [1]' }),
      ev({ type: 'done', queryId: 9, latencyMs: 5, topScore: 0.9, noAnswer: false }),
    ])

    expect(m).toMatchObject({
      answer: 'Hi there [1]',
      status: 'done',
      queryId: 9,
      sources: [source(1)],
    })
    expect(isNoAnswer(m)).toBe(false)
  })

  it('is running while streaming and not after done', () => {
    const streaming = run([ask, ev({ type: 'token', token: 'a' })])
    expect(isRunning(streaming)).toBe(true)

    const done = chatReducer(
      streaming,
      ev({ type: 'done', queryId: 1, latencyMs: 1, topScore: null, noAnswer: false }),
    )
    expect(isRunning(done)).toBe(false)
  })

  it('shows the "I don\'t know" state when the answer finishes with no sources', () => {
    const [m] = run([
      ask,
      ev({ type: 'sources', sources: [] }),
      ev({ type: 'token', token: "I don't know — that isn't covered in your documents." }),
      ev({ type: 'done', queryId: 2, latencyMs: 3, topScore: null, noAnswer: false }),
    ])

    expect(isNoAnswer(m)).toBe(true)
    expect(m.answer).toBe("I don't know — that isn't covered in your documents.")
  })

  it('shows the "I don\'t know" card and drops the sources when done says no_answer', () => {
    const message = "I don't know — that isn't covered in your documents."
    const streaming = run([
      ask,
      ev({ type: 'sources', sources: [source(1), source(2)] }),
      ev({ type: 'token', token: message }),
    ])
    expect(streaming[0].sources).toHaveLength(2)
    expect(isNoAnswer(streaming[0])).toBe(false)

    const [m] = chatReducer(
      streaming,
      ev({ type: 'done', queryId: 4, latencyMs: 9, topScore: 0.8, noAnswer: true }),
    )

    expect(isNoAnswer(m)).toBe(true)
    expect(m).toMatchObject({ sources: [], answer: message, queryId: 4, noAnswer: true })
  })

  it('keeps the sources of an answer that is not the no-answer message', () => {
    const [m] = run([
      ask,
      ev({ type: 'sources', sources: [source(1)] }),
      ev({ type: 'token', token: 'I could not find it in the provided documents.' }),
      ev({ type: 'done', queryId: 5, latencyMs: 9, topScore: 0.8, noAnswer: false }),
    ])

    expect(isNoAnswer(m)).toBe(false)
    expect(m.sources).toEqual([source(1)])
  })

  it('still shows the card for the zero-sources path even without the flag', () => {
    const [m] = run([
      ask,
      ev({ type: 'sources', sources: [] }),
      ev({ type: 'done', queryId: 6, latencyMs: 1, topScore: null, noAnswer: false }),
    ])

    expect(isNoAnswer(m)).toBe(true)
  })

  it('does not show the card for an errored or stopped answer that had no_answer text', () => {
    const [errored] = run([
      ask,
      ev({ type: 'sources', sources: [source(1)] }),
      ev({ type: 'error', message: 'x' }),
    ])
    expect(isNoAnswer(errored)).toBe(false)
    expect(errored.noAnswer).toBe(false)
  })

  it('does not call it "no answer" while it is still streaming or after an error', () => {
    expect(isNoAnswer(run([ask])[0])).toBe(false)
    expect(isNoAnswer(run([ask, ev({ type: 'error', message: 'x' })])[0])).toBe(false)
  })

  it('keeps the partial text when an error event arrives', () => {
    const [m] = run([
      ask,
      ev({ type: 'token', token: 'Partial' }),
      ev({ type: 'error', message: 'The model is busy.' }),
    ])

    expect(m).toMatchObject({
      status: 'error',
      error: 'The model is busy.',
      answer: 'Partial',
    })
  })

  it('marks a stream that ends without done as interrupted, but not a finished one', () => {
    const cut = run([ask, ev({ type: 'token', token: 'half' }), { type: 'finish', id: 1 }])
    expect(cut[0]).toMatchObject({
      status: 'error',
      error: INTERRUPTED_MESSAGE,
      answer: 'half',
    })

    const ok = run([
      ask,
      ev({ type: 'done', queryId: 1, latencyMs: 1, topScore: null, noAnswer: false }),
      { type: 'finish', id: 1 },
    ])
    expect(ok[0].status).toBe('done')
  })

  it('stops a running answer and keeps its text; stop does nothing once finished', () => {
    const stopped = run([ask, ev({ type: 'token', token: 'abc' }), { type: 'stop', id: 1 }])
    expect(stopped[0]).toMatchObject({ status: 'stopped', answer: 'abc' })

    const done = run([
      ask,
      ev({ type: 'done', queryId: 1, latencyMs: 1, topScore: null, noAnswer: false }),
      { type: 'stop', id: 1 },
    ])
    expect(done[0].status).toBe('done')
  })

  it('records a failure before streaming and can discard a message for a retry', () => {
    const failed = run([ask, { type: 'fail', id: 1, message: 'Missing or invalid API key.' }])
    expect(failed[0]).toMatchObject({
      status: 'error',
      error: 'Missing or invalid API key.',
    })

    expect(chatReducer(failed, { type: 'discard', id: 1 })).toEqual([])
  })

  it('only changes the message it is addressed to', () => {
    const state = run([
      ask,
      { type: 'ask', id: 2, question: 'Second?' },
      { type: 'event', id: 2, event: { type: 'token', token: 'x' } },
    ])

    expect(state[0].answer).toBe('')
    expect(state[1].answer).toBe('x')
  })

  it('applies a vote at once and rolls back to the previous vote on failure', () => {
    const voted = run([
      ask,
      ev({ type: 'done', queryId: 1, latencyMs: 1, topScore: 0.8, noAnswer: false }),
      { type: 'vote', id: 1, thumbs: 1 },
    ])
    expect(voted[0].thumbs).toBe(1)

    const changed = chatReducer(voted, { type: 'vote', id: 1, thumbs: -1 })
    expect(changed[0].thumbs).toBe(-1)

    const rolledBack = chatReducer(changed, {
      type: 'vote-failed',
      id: 1,
      previous: 1,
      message: 'Request failed (500).',
    })
    expect(rolledBack[0]).toMatchObject({ thumbs: 1, voteError: 'Request failed (500).' })

    const cleared = chatReducer(rolledBack, { type: 'vote', id: 1, thumbs: 1 })
    expect(cleared[0].voteError).toBe('')
  })
})
