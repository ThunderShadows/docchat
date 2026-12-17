import type { DocumentInfo } from '../api.ts'
import {
  filterDocuments,
  formatAdded,
  pagesLabel,
  totals,
  typeLabel,
} from '../upload.ts'

interface Props {
  docs: DocumentInfo[]
  query: string
  onQueryChange: (query: string) => void
  /** Ids the server reported as duplicates during this session. */
  duplicateIds: ReadonlySet<number>
  loading: boolean
  error: string
  onRetry: () => void
}

export default function DocumentsTable({
  docs,
  query,
  onQueryChange,
  duplicateIds,
  loading,
  error,
  onRetry,
}: Props) {
  const shown = filterDocuments(docs, query)
  const sum = totals(docs)

  let emptyMessage = ''
  if (loading && docs.length === 0) emptyMessage = 'Loading documents…'
  else if (docs.length === 0 && !error) {
    emptyMessage = 'No documents yet. Upload one on the left.'
  } else if (shown.length === 0 && !error) emptyMessage = 'No document matches that name.'

  return (
    <section className="library" aria-label="Your documents">
      <div className="library-top">
        <h2>Your documents ({docs.length})</h2>
        <input
          type="search"
          placeholder="Search by name…"
          aria-label="Search documents by name"
          value={query}
          onChange={(event) => onQueryChange(event.target.value)}
        />
      </div>

      {error && (
        <p className="library-error" role="alert">
          {error}{' '}
          <button type="button" className="link-button" onClick={onRetry}>
            Retry
          </button>
        </p>
      )}

      {shown.length > 0 && (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Type</th>
                <th>Pages</th>
                <th>Chunks</th>
                <th>Status</th>
                <th>Added</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((doc) => (
                <tr key={doc.id} className={duplicateIds.has(doc.id) ? 'row-dup' : ''}>
                  <td className="doc-name">{doc.filename}</td>
                  <td>{typeLabel(doc.file_type)}</td>
                  <td>{pagesLabel(doc)}</td>
                  <td>{doc.chunks}</td>
                  <td>
                    {duplicateIds.has(doc.id) ? (
                      <span className="pill pill-gray">Already ingested</span>
                    ) : (
                      <span className="pill pill-dark">Ready</span>
                    )}
                  </td>
                  <td className="muted">{formatAdded(doc.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {emptyMessage && <p className="library-empty muted">{emptyMessage}</p>}

      <p className="library-total muted">
        Total: {sum.files} {sum.files === 1 ? 'file' : 'files'} · {sum.chunks} chunks
      </p>
    </section>
  )
}
