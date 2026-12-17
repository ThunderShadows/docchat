import { describe, expect, it } from 'vitest'
import { createSseParser, readSse, type SseEvent } from './sse.ts'

// A realistic answer stream: sources, two tokens, done (the shape of ADR 0015).
const STREAM =
  'event: sources\ndata: {"sources": [{"id": 1}]}\n\n' +
  'event: token\ndata: {"token": "Hi "}\n\n' +
  'event: token\ndata: {"token": "there"}\n\n' +
  'event: done\ndata: {"query_id": 1, "latency_ms": 5, "top_score": 0.7}\n\n'

const EVENTS: SseEvent[] = [
  { event: 'sources', data: '{"sources": [{"id": 1}]}' },
  { event: 'token', data: '{"token": "Hi "}' },
  { event: 'token', data: '{"token": "there"}' },
  { event: 'done', data: '{"query_id": 1, "latency_ms": 5, "top_score": 0.7}' },
]

function parseChunks(chunks: string[]): SseEvent[] {
  const parser = createSseParser()
  return chunks.flatMap((chunk) => parser.push(chunk))
}

describe('createSseParser', () => {
  it('parses every event of a stream delivered in one chunk', () => {
    expect(parseChunks([STREAM])).toEqual(EVENTS)
  })

  it('gives the same events wherever the stream is cut in two', () => {
    for (let cut = 0; cut <= STREAM.length; cut++) {
      const chunks = [STREAM.slice(0, cut), STREAM.slice(cut)]
      expect(parseChunks(chunks), `cut at ${cut}`).toEqual(EVENTS)
    }
  })

  it('gives the same events when the stream arrives one character at a time', () => {
    expect(parseChunks(STREAM.split(''))).toEqual(EVENTS)
  })

  it('gives the same events for every cut of a CRLF stream', () => {
    const crlf = STREAM.replaceAll('\n', '\r\n')
    for (let cut = 0; cut <= crlf.length; cut++) {
      const chunks = [crlf.slice(0, cut), crlf.slice(cut)] // includes \r | \n cuts
      expect(parseChunks(chunks), `cut at ${cut}`).toEqual(EVENTS)
    }
  })

  it('holds an event back until its blank line arrives', () => {
    const parser = createSseParser()

    expect(parser.push('event: token\ndata: {"a": 1}\n')).toEqual([])
    expect(parser.push('\n')).toEqual([{ event: 'token', data: '{"a": 1}' }])
  })

  it('returns several events from one chunk and keeps the unfinished tail', () => {
    const parser = createSseParser()

    const first = parser.push('data: a\n\ndata: b\n\ndata: c')
    const second = parser.push('\n\n')

    expect(first.map((e) => e.data)).toEqual(['a', 'b'])
    expect(second.map((e) => e.data)).toEqual(['c'])
  })

  it('joins several data lines with a newline', () => {
    expect(parseChunks(['data: one\ndata: two\n\n'])).toEqual([
      { event: 'message', data: 'one\ntwo' },
    ])
  })

  it('names an event "message" by default and drops only one leading space', () => {
    expect(parseChunks(['data:  two spaces\n\ndata:none\n\n'])).toEqual([
      { event: 'message', data: ' two spaces' },
      { event: 'message', data: 'none' },
    ])
  })

  it('splits a line at the first colon only', () => {
    expect(parseChunks(['event: token\ndata: {"t": "a:b"}\n\n'])).toEqual([
      { event: 'token', data: '{"t": "a:b"}' },
    ])
  })

  it('ignores comments, unused fields and blocks without data', () => {
    const text = ': keep-alive\n\nid: 5\nretry: 10\n\nevent: ping\n\n'

    expect(parseChunks([text])).toEqual([])
  })

  it('accepts extra blank lines between events', () => {
    expect(parseChunks(['data: a\n\n\n\ndata: b\n\n']).map((e) => e.data)).toEqual([
      'a',
      'b',
    ])
  })

  it('drops an event that is cut off by the end of the stream', () => {
    expect(parseChunks(['event: token\ndata: {"x": 1}'])).toEqual([])
  })
})

function byteStream(
  parts: Uint8Array[],
  onCancel?: () => void,
): ReadableStream<Uint8Array> {
  let next = 0
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (next < parts.length) controller.enqueue(parts[next++])
      else controller.close()
    },
    cancel() {
      onCancel?.()
    },
  })
}

async function collect(stream: ReadableStream<Uint8Array>): Promise<SseEvent[]> {
  const events: SseEvent[] = []
  for await (const event of readSse(stream)) events.push(event)
  return events
}

describe('readSse', () => {
  const encoder = new TextEncoder()

  it('reads events from a byte stream', async () => {
    const bytes = encoder.encode(STREAM)
    const parts = [bytes.slice(0, 17), bytes.slice(17, 90), bytes.slice(90)]

    expect(await collect(byteStream(parts))).toEqual(EVENTS)
  })

  it('keeps a multi-byte character that is split across chunks', async () => {
    const text = 'event: token\ndata: {"token": "é — 漢字 🙂"}\n\n'
    const oneByteEach = Array.from(encoder.encode(text), (b) => new Uint8Array([b]))

    const events = await collect(byteStream(oneByteEach))

    expect(events).toEqual([{ event: 'token', data: '{"token": "é — 漢字 🙂"}' }])
  })

  it('cancels the underlying stream when the reader stops early', async () => {
    let cancelled = false
    const parts = [encoder.encode('data: a\n\n'), encoder.encode('data: b\n\n')]
    const events = readSse(byteStream(parts, () => (cancelled = true)))

    expect((await events.next()).value).toEqual({ event: 'message', data: 'a' })
    await events.return(undefined) // like `break` in a for-await loop

    expect(cancelled).toBe(true)
  })
})
