import { splitCitations } from '../chat.ts'

interface Props {
  text: string
  /** Ids of the sources that came with this answer; other [n] stay plain text. */
  sourceIds: readonly number[]
  /** When given, citations are buttons (latest answer); otherwise inert chips. */
  onCite?: (n: number) => void
}

/** Answer text with `[n]` turned into citation chips. Plain text, no Markdown. */
export default function CitationText({ text, sourceIds, onCite }: Props) {
  return (
    <>
      {splitCitations(text, sourceIds).map((segment, index) => {
        if (segment.type === 'text') return <span key={index}>{segment.text}</span>
        if (!onCite) {
          return (
            <span key={index} className="cite">
              {segment.n}
            </span>
          )
        }
        return (
          <button
            key={index}
            type="button"
            className="cite cite-button"
            aria-label={`Show source ${segment.n}`}
            onClick={() => onCite(segment.n)}
          >
            {segment.n}
          </button>
        )
      })}
    </>
  )
}
