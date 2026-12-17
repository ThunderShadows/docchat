import { useEffect, useReducer, useRef, useState, type FormEvent } from 'react'
import { Link } from 'react-router'
import {
  ApiError,
  askStream,
  listDocuments,
  sendFeedback,
  type Thumbs,
} from '../api.ts'
import { chatReducer, isRunning, type ChatMessage } from '../chat.ts'
import ChatMessageView from '../components/ChatMessageView.tsx'
import SourcesPanel from '../components/SourcesPanel.tsx'

export default function Chat() {
  const [messages, dispatch] = useReducer(chatReducer, [])
  const [question, setQuestion] = useState('')
  const [selected, setSelected] = useState<number | null>(null)
  const [docCount, setDocCount] = useState<number | null>(null)
  const nextId = useRef(1)
  const controller = useRef<AbortController | null>(null)
  const bottom = useRef<HTMLDivElement>(null)

  const running = isRunning(messages)
  const latest = messages.at(-1)

  // Is the library empty? (only a hint; a failure here is ignored)
  useEffect(() => {
    let cancelled = false
    listDocuments().then(
      (docs) => {
        if (!cancelled) setDocCount(docs.length)
      },
      () => undefined,
    )
    return () => {
      cancelled = true
    }
  }, [])

  // Cancel a running answer when leaving the screen.
  useEffect(() => () => controller.current?.abort(), [])

  // Keep the newest text in view while an answer streams in.
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'nearest' })
  }, [messages])

  // Bring the cited source card into view.
  useEffect(() => {
    if (selected === null) return
    document
      .getElementById(`source-${selected}`)
      ?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [selected])

  async function ask(text: string) {
    const id = nextId.current++
    dispatch({ type: 'ask', id, question: text })
    setSelected(null)
    const current = new AbortController()
    controller.current = current
    try {
      for await (const event of askStream(text, current.signal)) {
        dispatch({ type: 'event', id, event })
      }
      dispatch({ type: 'finish', id }) // no "done" event means the stream was cut
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        dispatch({ type: 'stop', id })
      } else {
        const message =
          error instanceof ApiError ? error.message : 'Something went wrong. Try again.'
        dispatch({ type: 'fail', id, message })
      }
    } finally {
      controller.current = null
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (text === '' || running) return
    setQuestion('')
    void ask(text)
  }

  async function vote(message: ChatMessage, thumbs: Thumbs) {
    if (message.queryId === null || message.thumbs === thumbs) return
    const previous = message.thumbs
    dispatch({ type: 'vote', id: message.id, thumbs }) // shown at once
    try {
      await sendFeedback(message.queryId, thumbs)
    } catch (error) {
      dispatch({
        type: 'vote-failed',
        id: message.id,
        previous,
        message:
          error instanceof ApiError ? error.message : 'Could not save your vote.',
      })
    }
  }

  function retry(message: ChatMessage) {
    dispatch({ type: 'discard', id: message.id })
    void ask(message.question)
  }

  return (
    <>
      <h1 className="visually-hidden">Chat</h1>
      <div className="chat-layout">
        <section className="conversation" aria-label="Conversation">
          {docCount === 0 && (
            <p className="hint">
              You have no documents yet.{' '}
              <Link to="/documents">Upload one on the Documents page</Link>, then ask
              a question.
            </p>
          )}

          <div className="messages">
            {messages.length === 0 && (
              <p className="muted">Ask a question about your documents.</p>
            )}
            {messages.map((message) => (
              <ChatMessageView
                key={message.id}
                message={message}
                isLatest={message.id === latest?.id}
                canRetry={!running}
                onCite={setSelected}
                onVote={(thumbs) => void vote(message, thumbs)}
                onRetry={() => retry(message)}
              />
            ))}
            <div ref={bottom} />
          </div>

          <form className="composer" onSubmit={submit}>
            <div className="composer-row">
              <label className="visually-hidden" htmlFor="question">
                Your question
              </label>
              <input
                id="question"
                type="text"
                autoComplete="off"
                maxLength={2000}
                placeholder="Ask a question about your documents…"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
              />
              {running ? (
                <button
                  type="button"
                  className="button button-outline"
                  onClick={() => controller.current?.abort()}
                >
                  Stop
                </button>
              ) : (
                <button
                  type="submit"
                  className="button button-dark"
                  disabled={question.trim() === ''}
                >
                  Send
                </button>
              )}
            </div>
            <p className="muted small">Each question is answered on its own.</p>
          </form>
        </section>

        <SourcesPanel latest={latest} selected={selected} />
      </div>
    </>
  )
}
