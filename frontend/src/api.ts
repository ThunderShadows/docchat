/**
 * The one place that talks to the backend: adds the user's access key, turns
 * error responses into ApiError, and tracks slow requests for the "waking the
 * server" banner (the free host sleeps when idle).
 */
import { readSse, type SseEvent } from './sse.ts'

export const KEY_STORAGE = 'docchat.apiKey'
export const WAKING_DELAY_MS = 5000
const DEFAULT_API_URL = 'http://localhost:8000'

// ---- Types (the shapes the backend returns) ----------------------------------

export type Thumbs = 1 | -1

export interface DocumentInfo {
  id: number
  filename: string
  file_type: string
  pages: number
  chunks: number
  created_at: string
}

export interface UploadResult {
  id: number
  filename: string
  chunks: number
  status: 'ingested' | 'already ingested'
}

export interface Source {
  id: number // the [n] used in the answer
  filename: string
  page: number
  text: string
  score: number
}

export interface Stats {
  count: number
  median_latency_ms: number | null
  avg_top_score: number | null
  thumbs_up_rate: number | null
}

export type AskEvent =
  | { type: 'sources'; sources: Source[] }
  | { type: 'token'; token: string }
  | { type: 'done'; queryId: number; latencyMs: number; topScore: number | null }
  | { type: 'error'; message: string }

export class ApiError extends Error {
  /** HTTP status, or 0 when the server could not be reached. */
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// ---- Access key (typed by the user, kept in this browser only) ---------------

export function getApiKey(): string {
  return localStorage.getItem(KEY_STORAGE) ?? ''
}

export function setApiKey(key: string): void {
  const trimmed = key.trim()
  if (trimmed) localStorage.setItem(KEY_STORAGE, trimmed)
  else localStorage.removeItem(KEY_STORAGE)
}

// ---- "Waking the server" state (read by the banner) --------------------------

let slowRequests = 0
const listeners = new Set<() => void>()

function notify(): void {
  listeners.forEach((listener) => listener())
}

export function subscribeWaking(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** True while any request has been waiting for its response longer than 5 s. */
export function isWaking(): boolean {
  return slowRequests > 0
}

// ---- Requests ----------------------------------------------------------------

function baseUrl(): string {
  const configured: unknown = import.meta.env.VITE_API_URL
  const url =
    typeof configured === 'string' && configured !== ''
      ? configured
      : DEFAULT_API_URL
  return url.replace(/\/+$/, '')
}

async function errorFrom(response: Response): Promise<ApiError> {
  let message = `Request failed (${response.status}).`
  try {
    const body: unknown = await response.json()
    if (
      typeof body === 'object' &&
      body !== null &&
      'detail' in body &&
      typeof body.detail === 'string'
    ) {
      message = body.detail // the backend's friendly text (401, 429, 503, ...)
    }
  } catch {
    // Not JSON: keep the generic message.
  }
  return new ApiError(response.status, message)
}

/**
 * fetch + key header + error handling. "Waiting" means waiting for the response
 * headers; once a streamed answer has started, the banner is already off.
 */
async function apiFetch(
  path: string,
  init: RequestInit = {},
  key: string = getApiKey(), // override: check a key before it is saved
): Promise<Response> {
  const headers = new Headers(init.headers)
  if (key) headers.set('X-API-Key', key)

  let flaggedSlow = false
  const timer = setTimeout(() => {
    flaggedSlow = true
    slowRequests += 1
    notify()
  }, WAKING_DELAY_MS)

  try {
    let response: Response
    try {
      response = await fetch(`${baseUrl()}${path}`, { ...init, headers })
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw error // the caller cancelled; not a failure
      }
      throw new ApiError(0, 'Could not reach the server.')
    }
    if (!response.ok) throw await errorFrom(response)
    return response
  } finally {
    clearTimeout(timer)
    if (flaggedSlow) {
      slowRequests -= 1
      notify()
    }
  }
}

function postJson(path: string, body: unknown, signal?: AbortSignal) {
  return apiFetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  return (await apiFetch('/api/documents')).json()
}

export async function uploadDocument(file: File): Promise<UploadResult> {
  const form = new FormData() // the browser sets the multipart Content-Type
  form.append('file', file)
  return (await apiFetch('/api/documents', { method: 'POST', body: form })).json()
}

export async function sendFeedback(
  queryId: number,
  thumbs: Thumbs,
): Promise<void> {
  await postJson(`/api/queries/${queryId}/feedback`, { thumbs })
}

export async function getStats(): Promise<Stats> {
  return (await apiFetch('/api/stats')).json()
}

/**
 * Asks the server whether it accepts `key` (a cheap GET /api/stats) without
 * saving it. Resolves when accepted; throws ApiError (401 = key not accepted).
 */
export async function checkApiKey(key: string): Promise<void> {
  await apiFetch('/api/stats', {}, key.trim())
}

// ---- Ask (streamed) ----------------------------------------------------------

const ASK_EVENT_NAMES = ['sources', 'token', 'done', 'error']

/** Turn one SSE event into a typed one; unknown event names are ignored. */
export function toAskEvent(event: SseEvent): AskEvent | null {
  if (!ASK_EVENT_NAMES.includes(event.event)) return null
  const data = JSON.parse(event.data) // the backend's own JSON (ADR 0015); not re-validated
  switch (event.event) {
    case 'sources':
      return { type: 'sources', sources: data.sources }
    case 'token':
      return { type: 'token', token: data.token }
    case 'done':
      return {
        type: 'done',
        queryId: data.query_id,
        latencyMs: data.latency_ms,
        topScore: data.top_score,
      }
    default:
      return { type: 'error', message: data.message }
  }
}

/**
 * Ask a question and yield events as they arrive: sources, many tokens, then
 * done (or error). Throws ApiError for failures before the stream starts
 * (401 wrong key, 429, 503). Pass `signal` to cancel.
 */
export async function* askStream(
  question: string,
  signal?: AbortSignal,
): AsyncGenerator<AskEvent> {
  const response = await postJson('/api/ask', { question }, signal)
  if (!response.body) {
    throw new ApiError(0, 'The browser did not provide a response stream.')
  }
  for await (const sseEvent of readSse(response.body)) {
    const event = toAskEvent(sseEvent)
    if (event) yield event
  }
}
