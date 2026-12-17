/** Pure chat logic: citation parsing and the message reducer (easy to unit-test). */
import type { AskEvent, Source, Thumbs } from './api.ts'

// ---- Citations ----------------------------------------------------------------

export type Segment =
  | { type: 'text'; text: string }
  | { type: 'cite'; n: number }

/**
 * Splits answer text into plain text and `[n]` citations. Only numbers that
 * match a real source become citations; `[7]` with 3 sources stays plain text.
 */
export function splitCitations(
  text: string,
  validIds: readonly number[],
): Segment[] {
  const valid = new Set(validIds)
  const segments: Segment[] = []
  let plain = ''
  let last = 0
  for (const match of text.matchAll(/\[(\d{1,3})\]/g)) {
    const n = Number(match[1])
    if (!valid.has(n)) continue // not a known source: leave it in the text
    plain += text.slice(last, match.index)
    if (plain !== '') segments.push({ type: 'text', text: plain })
    plain = ''
    segments.push({ type: 'cite', n })
    last = match.index + match[0].length
  }
  plain += text.slice(last)
  if (plain !== '') segments.push({ type: 'text', text: plain })
  return segments
}

// ---- Messages -----------------------------------------------------------------

export type MessageStatus = 'streaming' | 'done' | 'error' | 'stopped'

export interface ChatMessage {
  id: number
  question: string
  answer: string
  sources: Source[]
  status: MessageStatus
  error: string
  queryId: number | null
  thumbs: Thumbs | null
  voteError: string
}

export type ChatAction =
  | { type: 'ask'; id: number; question: string }
  | { type: 'event'; id: number; event: AskEvent }
  | { type: 'fail'; id: number; message: string }
  | { type: 'finish'; id: number } // the stream ended
  | { type: 'stop'; id: number } // the user cancelled
  | { type: 'discard'; id: number }
  | { type: 'vote'; id: number; thumbs: Thumbs }
  | { type: 'vote-failed'; id: number; previous: Thumbs | null; message: string }

export const INTERRUPTED_MESSAGE = 'The connection was interrupted.'

/** Finished with no sources: the "I don't know" card. */
export function isNoAnswer(message: ChatMessage): boolean {
  return message.status === 'done' && message.sources.length === 0
}

export function isRunning(messages: readonly ChatMessage[]): boolean {
  return messages.some((message) => message.status === 'streaming')
}

function change(
  state: ChatMessage[],
  id: number,
  patch: (message: ChatMessage) => Partial<ChatMessage>,
): ChatMessage[] {
  return state.map((message) =>
    message.id === id ? { ...message, ...patch(message) } : message,
  )
}

export function chatReducer(
  state: ChatMessage[],
  action: ChatAction,
): ChatMessage[] {
  switch (action.type) {
    case 'ask':
      return [
        ...state,
        {
          id: action.id,
          question: action.question,
          answer: '',
          sources: [],
          status: 'streaming',
          error: '',
          queryId: null,
          thumbs: null,
          voteError: '',
        },
      ]
    case 'event': {
      const { event } = action
      switch (event.type) {
        case 'sources':
          return change(state, action.id, () => ({ sources: event.sources }))
        case 'token':
          return change(state, action.id, (m) => ({ answer: m.answer + event.token }))
        case 'done':
          return change(state, action.id, () => ({
            status: 'done',
            queryId: event.queryId,
          }))
        case 'error':
          return change(state, action.id, () => ({
            status: 'error',
            error: event.message,
          }))
      }
      return state
    }
    case 'fail':
      return change(state, action.id, () => ({
        status: 'error',
        error: action.message,
      }))
    case 'finish':
      // A stream that ends without a done event was cut off.
      return change(state, action.id, (m) =>
        m.status === 'streaming'
          ? { status: 'error', error: INTERRUPTED_MESSAGE }
          : {},
      )
    case 'stop':
      return change(state, action.id, (m) =>
        m.status === 'streaming' ? { status: 'stopped' } : {},
      )
    case 'discard':
      return state.filter((message) => message.id !== action.id)
    case 'vote':
      return change(state, action.id, () => ({
        thumbs: action.thumbs,
        voteError: '',
      }))
    case 'vote-failed':
      return change(state, action.id, () => ({
        thumbs: action.previous,
        voteError: action.message,
      }))
  }
}
