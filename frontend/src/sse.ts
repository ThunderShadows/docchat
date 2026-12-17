/**
 * Server-sent events over fetch.
 *
 * The browser's EventSource only does GET without custom headers, but /api/ask
 * is a POST that needs X-API-Key, so the response body is read as a byte stream
 * and parsed here. The parser follows the SSE format
 * (https://html.spec.whatwg.org/multipage/server-sent-events.html) for what the
 * backend sends: `event:` and `data:` lines, events ended by a blank line.
 */

export interface SseEvent {
  event: string
  data: string
}

function parseBlock(block: string): SseEvent | null {
  let event = 'message'
  const data: string[] = []
  for (const line of block.split('\n')) {
    if (line === '' || line.startsWith(':')) continue // blank or comment
    const colon = line.indexOf(':')
    const field = colon === -1 ? line : line.slice(0, colon)
    let value = colon === -1 ? '' : line.slice(colon + 1)
    if (value.startsWith(' ')) value = value.slice(1) // only one space is dropped
    if (field === 'event') event = value
    else if (field === 'data') data.push(value)
    // `id` and `retry` are not used by this app.
  }
  return data.length > 0 ? { event, data: data.join('\n') } : null
}

/**
 * A stateful parser: feed it text chunks of any size and it returns the events
 * that became complete. An event is complete when its blank line has arrived,
 * so a chunk may end in the middle of a line or between the two newlines.
 * Line endings are `\n` or `\r\n`.
 */
export function createSseParser() {
  let buffer = ''
  return {
    push(chunk: string): SseEvent[] {
      // Normalising the whole buffer (not just the chunk) joins a `\r` and a
      // `\n` that arrived in different chunks.
      buffer = (buffer + chunk).replace(/\r\n/g, '\n')
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop() ?? '' // the last piece is not finished yet
      const events: SseEvent[] = []
      for (const block of blocks) {
        const event = parseBlock(block)
        if (event) events.push(event)
      }
      return events
    },
  }
}

/**
 * Read a response body as a stream of events. Bytes are decoded with a
 * streaming TextDecoder so a multi-byte character split across two network
 * chunks stays intact. An event cut off by the end of the stream is dropped, as
 * the SSE spec says. Stopping early (break, return, throw) cancels the stream.
 */
export async function* readSse(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<SseEvent> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  const parser = createSseParser()
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      yield* parser.push(decoder.decode(value, { stream: true }))
    }
  } finally {
    await reader.cancel().catch(() => undefined)
  }
}
