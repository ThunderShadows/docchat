import { useCallback, useEffect, useState } from 'react'
import { ApiError, listDocuments, type DocumentInfo, type UploadResult } from '../api.ts'
import DocumentsTable from '../components/DocumentsTable.tsx'
import UploadPanel from '../components/UploadPanel.tsx'

export default function Documents() {
  const [docs, setDocs] = useState<DocumentInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [duplicateIds, setDuplicateIds] = useState<ReadonlySet<number>>(new Set())

  const [reloads, setReloads] = useState(0) // bump to load the list again

  useEffect(() => {
    let cancelled = false
    listDocuments().then(
      (list) => {
        if (cancelled) return
        setDocs(list)
        setError('')
        setLoading(false)
      },
      (failure: unknown) => {
        if (cancelled) return
        setError(
          failure instanceof ApiError ? failure.message : 'Could not load documents.',
        )
        setLoading(false)
      },
    )
    return () => {
      cancelled = true // a late answer must not overwrite newer state
    }
  }, [reloads])

  const refresh = useCallback(() => setReloads((count) => count + 1), [])

  function onUploaded(result: UploadResult) {
    if (result.status === 'already ingested') {
      // The server stored nothing new; mark the existing row for this session.
      setDuplicateIds((current) => new Set(current).add(result.id))
    }
    refresh()
  }

  return (
    <>
      <h1 className="visually-hidden">Documents</h1>
      <div className="documents-layout">
        <UploadPanel onUploaded={onUploaded} />
        <DocumentsTable
          docs={docs}
          query={query}
          onQueryChange={setQuery}
          duplicateIds={duplicateIds}
          loading={loading}
          error={error}
          onRetry={() => {
            setLoading(true)
            refresh()
          }}
        />
      </div>
    </>
  )
}
