import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  ApiError,
  KEY_STORAGE,
  WAKING_DELAY_MS,
  askStream,
  checkApiKey,
  getApiKey,
  getStats,
  isWaking,
  listDocuments,
  sendFeedback,
  setApiKey,
  subscribeWaking,
  toAskEvent,
  uploadDocument,
  type AskEvent,
} from './api.ts'

const BASE = 'http://api.test'
const STATS = {
  count: 0,
  median_latency_ms: null,
  avg_top_score: null,
  thumbs_up_rate: null,
}

function memoryStorage(): Storage {
  const data = new Map<string, string>()
  return {
    get length() {
      return data.size
    },
    clear: () => data.clear(),
    getItem: (key) => data.get(key) ?? null,
    key: (index) => [...data.keys()][index] ?? null,
    removeItem: (key) => {
      data.delete(key)
    },
    setItem: (key, value) => {
      data.set(key, value)
    },
  }
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function textStream(text: string, cuts: number[]): Response {
  const bytes = new TextEncoder().encode(text)
  const edges = [0, ...cuts, bytes.length]
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < edges.length - 1; i++) {
        controller.enqueue(bytes.slice(edges[i], edges[i + 1]))
      }
      controller.close()
    },
  })
  return new Response(body, { headers: { 'Content-Type': 'text/event-stream' } })
}

async function failure(promise: Promise<unknown>): Promise<unknown> {
  try {
    await promise
  } catch (error) {
    return error
  }
  throw new Error('expected the promise to reject')
}

const fetchMock = vi.fn<typeof fetch>()

function lastCall(): { url: string; init: RequestInit; headers: Headers } {
  const [url, init = {}] = fetchMock.mock.calls[fetchMock.mock.calls.length - 1]
  return { url: String(url), init, headers: new Headers(init.headers) }
}

beforeEach(() => {
  vi.stubGlobal('localStorage', memoryStorage())
  vi.stubGlobal('fetch', fetchMock)
  vi.stubEnv('VITE_API_URL', `${BASE}/`)
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
  fetchMock.mockReset()
})

describe('access key', () => {
  it('sends the stored key as X-API-Key', async () => {
    setApiKey('secret-key')
    fetchMock.mockResolvedValue(json([]))

    await listDocuments()

    const { url, headers } = lastCall()
    expect(url).toBe(`${BASE}/api/documents`)
    expect(headers.get('X-API-Key')).toBe('secret-key')
  })

  it('sends no key header when none is stored', async () => {
    fetchMock.mockResolvedValue(json([]))

    await listDocuments()

    expect(lastCall().headers.has('X-API-Key')).toBe(false)
  })

  it('reads the key at request time, so a key saved later is used', async () => {
    fetchMock.mockImplementation(() => Promise.resolve(json([])))

    await listDocuments()
    setApiKey('typed-later')
    await listDocuments()

    expect(lastCall().headers.get('X-API-Key')).toBe('typed-later')
  })

  it('trims the key and removes it when it is empty', () => {
    setApiKey('  abc  ')
    expect(getApiKey()).toBe('abc')

    setApiKey('   ')
    expect(getApiKey()).toBe('')
    expect(localStorage.getItem(KEY_STORAGE)).toBeNull()
  })

  it('falls back to the local backend when VITE_API_URL is empty', async () => {
    vi.stubEnv('VITE_API_URL', '')
    fetchMock.mockResolvedValue(json([]))

    await listDocuments()

    expect(lastCall().url).toBe('http://localhost:8000/api/documents')
  })
})

describe('errors', () => {
  it('turns an error response into an ApiError with the server message', async () => {
    fetchMock.mockResolvedValue(json({ detail: 'Missing or invalid API key.' }, 401))

    const error = await failure(listDocuments())

    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ status: 401, message: 'Missing or invalid API key.' })
  })

  it('uses a generic message when the body has no text detail', async () => {
    fetchMock.mockResolvedValueOnce(new Response('oops', { status: 502 }))
    fetchMock.mockResolvedValueOnce(json({ detail: [{ msg: 'bad' }] }, 422))

    expect(await failure(listDocuments())).toMatchObject({
      status: 502,
      message: 'Request failed (502).',
    })
    expect(await failure(listDocuments())).toMatchObject({
      status: 422,
      message: 'Request failed (422).',
    })
  })

  it('reports an unreachable server as status 0', async () => {
    fetchMock.mockRejectedValue(new TypeError('Failed to fetch'))

    expect(await failure(listDocuments())).toMatchObject({
      status: 0,
      message: 'Could not reach the server.',
    })
  })

  it('lets a cancelled request through unchanged', async () => {
    fetchMock.mockRejectedValue(new DOMException('Aborted', 'AbortError'))

    expect(await failure(listDocuments())).toMatchObject({ name: 'AbortError' })
  })
})

describe('waking the server banner', () => {
  function pendingResponse() {
    let respond!: (response: Response) => void
    let fail!: (error: Error) => void
    const promise = new Promise<Response>((resolve, reject) => {
      respond = resolve
      fail = reject
    })
    return { promise, respond, fail }
  }

  it('turns on after 5 seconds of waiting and off when the response arrives', async () => {
    vi.useFakeTimers()
    const server = pendingResponse()
    fetchMock.mockReturnValue(server.promise)
    const changes: boolean[] = []
    const unsubscribe = subscribeWaking(() => changes.push(isWaking()))

    const request = getStats()
    await vi.advanceTimersByTimeAsync(WAKING_DELAY_MS - 1)
    expect(isWaking()).toBe(false)
    await vi.advanceTimersByTimeAsync(1)
    expect(isWaking()).toBe(true)

    server.respond(json(STATS))
    await request

    expect(isWaking()).toBe(false)
    expect(changes).toEqual([true, false])
    unsubscribe()
  })

  it('never shows for a request that answers in time', async () => {
    vi.useFakeTimers()
    fetchMock.mockResolvedValue(json(STATS))
    const changes: boolean[] = []
    const unsubscribe = subscribeWaking(() => changes.push(isWaking()))

    await getStats()
    await vi.advanceTimersByTimeAsync(WAKING_DELAY_MS * 2)

    expect(isWaking()).toBe(false)
    expect(changes).toEqual([])
    unsubscribe()
  })

  it('turns off when a slow request fails', async () => {
    vi.useFakeTimers()
    const server = pendingResponse()
    fetchMock.mockReturnValue(server.promise)

    const outcome = failure(getStats())
    await vi.advanceTimersByTimeAsync(WAKING_DELAY_MS)
    expect(isWaking()).toBe(true)
    server.fail(new TypeError('Failed to fetch'))

    expect(await outcome).toMatchObject({ status: 0 })
    expect(isWaking()).toBe(false)
  })

  it('stays on until the last slow request has finished', async () => {
    vi.useFakeTimers()
    const first = pendingResponse()
    const second = pendingResponse()
    fetchMock.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)

    const one = getStats()
    const two = getStats()
    await vi.advanceTimersByTimeAsync(WAKING_DELAY_MS)
    first.respond(json(STATS))
    await one
    expect(isWaking()).toBe(true)

    second.respond(json(STATS))
    await two
    expect(isWaking()).toBe(false)
  })
})

describe('requests', () => {
  it('uploads a file as multipart form data without a manual content type', async () => {
    fetchMock.mockResolvedValue(
      json({ id: 1, filename: 'a.txt', chunks: 1, status: 'ingested' }, 201),
    )
    const file = new File(['hello'], 'a.txt', { type: 'text/plain' })

    const result = await uploadDocument(file)

    const { url, init, headers } = lastCall()
    expect(result.status).toBe('ingested')
    expect(url).toBe(`${BASE}/api/documents`)
    expect(init.method).toBe('POST')
    expect(init.body).toBeInstanceOf(FormData)
    expect((init.body as FormData).get('file')).toBeInstanceOf(File)
    expect(headers.has('Content-Type')).toBe(false)
  })

  it('posts a vote to the feedback route', async () => {
    fetchMock.mockResolvedValue(json({ id: 7, thumbs: -1 }))

    await sendFeedback(7, -1)

    const { url, init, headers } = lastCall()
    expect(url).toBe(`${BASE}/api/queries/7/feedback`)
    expect(init.method).toBe('POST')
    expect(headers.get('Content-Type')).toBe('application/json')
    expect(JSON.parse(String(init.body))).toEqual({ thumbs: -1 })
  })
})

describe('askStream', () => {
  const SOURCE = { id: 1, filename: 'a.txt', page: 1, text: 't', score: 0.9 }
  const STREAM =
    `event: sources\ndata: ${JSON.stringify({ sources: [SOURCE] })}\n\n` +
    'event: token\ndata: {"token": "Hi "}\n\n' +
    'event: ping\ndata: {}\n\n' +
    'event: token\ndata: {"token": "there"}\n\n' +
    'event: done\ndata: {"query_id": 3, "latency_ms": 12, "top_score": 0.9}\n\n'

  it('yields typed events, sends the key and question, and skips unknown events', async () => {
    setApiKey('k')
    fetchMock.mockResolvedValue(textStream(STREAM, [20, 75, 140]))

    const events: AskEvent[] = []
    for await (const event of askStream('What?')) events.push(event)

    expect(events).toEqual([
      { type: 'sources', sources: [SOURCE] },
      { type: 'token', token: 'Hi ' },
      { type: 'token', token: 'there' },
      { type: 'done', queryId: 3, latencyMs: 12, topScore: 0.9, noAnswer: false },
    ])
    const { url, init, headers } = lastCall()
    expect(url).toBe(`${BASE}/api/ask`)
    expect(init.method).toBe('POST')
    expect(headers.get('X-API-Key')).toBe('k')
    expect(headers.get('Content-Type')).toBe('application/json')
    expect(JSON.parse(String(init.body))).toEqual({ question: 'What?' })
  })

  it('throws an ApiError when the server refuses before streaming', async () => {
    fetchMock.mockResolvedValue(json({ detail: 'The model is busy.' }, 503))

    const error = await failure(askStream('What?').next())

    expect(error).toMatchObject({ status: 503, message: 'The model is busy.' })
  })

  it('passes the abort signal to fetch', async () => {
    fetchMock.mockResolvedValue(textStream(STREAM, []))
    const controller = new AbortController()

    await askStream('What?', controller.signal).next()

    expect(lastCall().init.signal).toBe(controller.signal)
  })
})

describe('checkApiKey', () => {
  it('sends the typed key to /api/stats without saving it', async () => {
    setApiKey('old-key')
    fetchMock.mockResolvedValue(json(STATS))

    await checkApiKey('  typed-key ')

    const { url, headers } = lastCall()
    expect(url).toBe(`${BASE}/api/stats`)
    expect(headers.get('X-API-Key')).toBe('typed-key')
    expect(getApiKey()).toBe('old-key')
  })

  it('rejects with a 401 ApiError when the key is not accepted', async () => {
    fetchMock.mockResolvedValue(json({ detail: 'Missing or invalid API key.' }, 401))

    expect(await failure(checkApiKey('wrong'))).toMatchObject({ status: 401 })
    expect(getApiKey()).toBe('')
  })
})

describe('toAskEvent', () => {
  it('maps an error event, a done event without a score, and ignores others', () => {
    expect(toAskEvent({ event: 'error', data: '{"message": "Try again."}' })).toEqual({
      type: 'error',
      message: 'Try again.',
    })
    expect(
      toAskEvent({
        event: 'done',
        data: '{"query_id": 2, "latency_ms": 5, "top_score": null}',
      }),
    ).toEqual({
      type: 'done',
      queryId: 2,
      latencyMs: 5,
      topScore: null,
      noAnswer: false,
    })
    expect(toAskEvent({ event: 'message', data: 'not json' })).toBeNull()
  })

  it('reads no_answer from a done event, and treats a missing field as false', () => {
    expect(
      toAskEvent({
        event: 'done',
        data: '{"query_id": 2, "latency_ms": 5, "top_score": 0.7, "no_answer": true}',
      }),
    ).toMatchObject({ type: 'done', noAnswer: true })
    expect(
      toAskEvent({
        event: 'done',
        data: '{"query_id": 2, "latency_ms": 5, "top_score": 0.7}',
      }),
    ).toMatchObject({ type: 'done', noAnswer: false })
    expect(
      toAskEvent({
        event: 'done',
        data: '{"query_id": 2, "latency_ms": 5, "top_score": 0.7, "no_answer": "yes"}',
      }),
    ).toMatchObject({ noAnswer: false })
  })
})
