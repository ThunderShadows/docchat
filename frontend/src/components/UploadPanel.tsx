import { useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { ApiError, uploadDocument, type UploadResult } from '../api.ts'
import { MAX_UPLOAD_MB, validateFile } from '../upload.ts'

type ItemState = 'queued' | 'sending' | 'ready' | 'duplicate' | 'error'

interface Item {
  key: number
  name: string
  state: ItemState
  message: string
}

interface Props {
  /** Called after every finished upload (new or duplicate) so the list can reload. */
  onUploaded: (result: UploadResult) => void
}

const STATE_LABEL: Record<ItemState, string> = {
  queued: 'Waiting',
  sending: 'Uploading and processing on the server…',
  ready: 'Ready',
  duplicate: 'Already ingested',
  error: 'Failed',
}

/**
 * Dropzone + sequential upload queue. The server answers only when the file is
 * stored and indexed, so the only honest states are: waiting, in progress, done.
 */
export default function UploadPanel({ onUploaded }: Props) {
  const [items, setItems] = useState<Item[]>([])
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const nextKey = useRef(0)
  const pending = useRef<{ key: number; file: File }[]>([])
  const running = useRef(false)

  function update(key: number, patch: Partial<Item>) {
    setItems((current) =>
      current.map((item) => (item.key === key ? { ...item, ...patch } : item)),
    )
  }

  async function drain() {
    if (running.current) return // one file at a time (free embedding quota)
    running.current = true
    try {
      for (let next = pending.current.shift(); next; next = pending.current.shift()) {
        update(next.key, { state: 'sending' })
        try {
          const result = await uploadDocument(next.file)
          const duplicate = result.status === 'already ingested'
          update(next.key, { state: duplicate ? 'duplicate' : 'ready' })
          onUploaded(result)
        } catch (error) {
          const message =
            error instanceof ApiError ? error.message : 'Upload failed. Try again.'
          update(next.key, { state: 'error', message })
        }
      }
    } finally {
      running.current = false
    }
  }

  function addFiles(files: FileList | File[]) {
    const added: Item[] = []
    for (const file of Array.from(files)) {
      const key = nextKey.current++
      const problem = validateFile(file)
      if (problem) {
        added.push({ key, name: file.name, state: 'error', message: problem })
      } else {
        added.push({ key, name: file.name, state: 'queued', message: '' })
        pending.current.push({ key, file })
      }
    }
    if (added.length === 0) return
    setItems((current) => [...added, ...current].slice(0, 8))
    void drain()
  }

  function onPick(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.files) addFiles(event.target.files)
    event.target.value = '' // lets the same file be picked again
  }

  function onDrop(event: DragEvent) {
    event.preventDefault()
    setDragging(false)
    addFiles(event.dataTransfer.files)
  }

  const active = items.find((item) => item.state === 'sending')
  const waiting = items.filter((item) => item.state === 'queued').length

  return (
    <div className="upload-panel">
      <div
        className={dragging ? 'dropzone dragging' : 'dropzone'}
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <div className="dropzone-icon" aria-hidden="true">
          ⇧
        </div>
        <h2>Drop files here</h2>
        <p className="muted">PDF, .txt or .md · max size {MAX_UPLOAD_MB} MB</p>
        <button
          type="button"
          className="button button-outline"
          onClick={() => inputRef.current?.click()}
        >
          Browse files
        </button>
        <input
          ref={inputRef}
          type="file"
          className="visually-hidden"
          accept=".pdf,.txt,.md"
          multiple
          tabIndex={-1}
          aria-label="Choose files to upload"
          onChange={onPick}
        />
      </div>

      {active && (
        <div className="card progress-card" role="status">
          <h2>Uploading {active.name}</h2>
          <div className="steps">
            <span className="step step-active">Uploading and processing…</span>
            <span aria-hidden="true">→</span>
            <span className="step step-pending">Ready</span>
          </div>
          <div className="bar" aria-hidden="true">
            <div className="bar-indeterminate" />
          </div>
          <p className="muted small">
            The server stores and indexes the file before it answers, so large
            files can take a while.
            {waiting > 0 && ` ${waiting} more waiting.`}
          </p>
        </div>
      )}

      {items.length > 0 && (
        <ul className="upload-list" aria-label="Uploads this session">
          {items.map((item) => (
            <li key={item.key} className={`upload-item upload-${item.state}`}>
              <span className="upload-name">{item.name}</span>
              <span className="upload-state">
                {item.state === 'error'
                  ? `Failed: ${item.message}`
                  : STATE_LABEL[item.state]}
              </span>
            </li>
          ))}
        </ul>
      )}

      <div className="note-card">
        <strong>Duplicate?</strong> Each file is hashed (SHA-256). The same file
        again shows “Already ingested” and nothing is stored twice.
      </div>
    </div>
  )
}
