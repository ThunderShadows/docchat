import { isNoAnswer, type ChatMessage } from '../chat.ts'

interface Props {
  /** The latest message, if any. */
  latest: ChatMessage | undefined
  /** The source number highlighted by a citation click. */
  selected: number | null
}

export default function SourcesPanel({ latest, selected }: Props) {
  let body
  if (!latest) {
    body = <p className="muted small">Sources for your latest answer appear here.</p>
  } else if (latest.sources.length > 0) {
    body = latest.sources.map((source) => (
      <article
        key={source.id}
        id={`source-${source.id}`}
        className={selected === source.id ? 'source-card selected' : 'source-card'}
      >
        <span className="chip chip-dark">
          [{source.id}] {source.filename} · p.{source.page}
        </span>
        <p className="snippet">{source.text}</p>
        <p className="muted small">score {source.score.toFixed(2)}</p>
      </article>
    ))
  } else if (latest.status === 'streaming') {
    body = <p className="muted small">Searching your documents…</p>
  } else if (isNoAnswer(latest)) {
    body = <p className="muted small">No sources for this answer.</p>
  } else {
    body = <p className="muted small">No sources were received.</p>
  }

  return (
    <aside className="sources" aria-label="Sources">
      <div className="sources-top">
        <h2>Sources</h2>
        <span className="muted small">for the latest answer</span>
      </div>
      {body}
      {latest && latest.sources.length > 0 && (
        <p className="muted small">Click [1] in the answer to highlight its card.</p>
      )}
    </aside>
  )
}
