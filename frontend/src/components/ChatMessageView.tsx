import type { Thumbs } from '../api.ts'
import { isNoAnswer, type ChatMessage } from '../chat.ts'
import CitationText from './CitationText.tsx'

interface Props {
  message: ChatMessage
  /** Only the latest answer has live citation buttons (the panel shows its sources). */
  isLatest: boolean
  canRetry: boolean
  onCite: (n: number) => void
  onVote: (thumbs: Thumbs) => void
  onRetry: () => void
}

export default function ChatMessageView({
  message,
  isLatest,
  canRetry,
  onCite,
  onVote,
  onRetry,
}: Props) {
  const streaming = message.status === 'streaming'

  return (
    <div className="exchange">
      <p className="bubble-question">{message.question}</p>

      {isNoAnswer(message) ? (
        <div className="answer-card answer-none">
          <p className="answer-text">{message.answer}</p>
          <p className="muted small">No sources shown</p>
        </div>
      ) : (
        <div className="answer-card" aria-busy={streaming}>
          <p className="answer-text">
            <CitationText
              text={message.answer}
              sourceIds={message.sources.map((source) => source.id)}
              onCite={isLatest ? onCite : undefined}
            />
            {streaming && message.answer === '' && (
              <span className="muted">Searching your documents…</span>
            )}
            {streaming && <span className="cursor" aria-hidden="true" />}
          </p>

          {message.status === 'stopped' && <p className="muted small">Stopped.</p>}

          {message.status === 'error' && (
            <p className="answer-error" role="alert">
              {message.error}{' '}
              {canRetry && (
                <button type="button" className="link-button" onClick={onRetry}>
                  Try again
                </button>
              )}
            </p>
          )}

          {message.status === 'done' && message.queryId !== null && (
            <div className="votes-row">
              <button
                type="button"
                className="vote vote-button"
                aria-pressed={message.thumbs === 1}
                aria-label="This answer was helpful"
                onClick={() => onVote(1)}
              >
                👍
              </button>
              <button
                type="button"
                className="vote vote-button"
                aria-pressed={message.thumbs === -1}
                aria-label="This answer was not helpful"
                onClick={() => onVote(-1)}
              >
                👎
              </button>
              <span className="muted small">
                {message.voteError || 'Was this answer helpful?'}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
