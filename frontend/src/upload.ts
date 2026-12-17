/** Small pure helpers for the Documents screen (easy to unit-test). */
import type { DocumentInfo } from './api.ts'

// Same limit as the backend (MAX_UPLOAD_BYTES in main.py): fail fast in the browser.
export const MAX_UPLOAD_MB = 10
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
export const ACCEPTED_EXTENSIONS = ['.pdf', '.txt', '.md'] as const

/** Why a file cannot be uploaded, or null when it can. */
export function validateFile(file: { name: string; size: number }): string | null {
  const name = file.name.toLowerCase()
  if (!ACCEPTED_EXTENSIONS.some((extension) => name.endsWith(extension))) {
    return 'Only PDF, .txt and .md files are accepted.'
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `File is larger than ${MAX_UPLOAD_MB} MB.`
  }
  return null
}

/** "pdf" -> "PDF". */
export function typeLabel(fileType: string): string {
  return fileType.toUpperCase()
}

/** Pages are only meaningful for PDFs; text files are one "page". */
export function pagesLabel(doc: Pick<DocumentInfo, 'file_type' | 'pages'>): string {
  return doc.file_type.toLowerCase() === 'pdf' ? String(doc.pages) : '–'
}

/** "2026-12-06T09:30:00+00:00" -> "Dec 6" (in the viewer's time zone). */
export function formatAdded(iso: string, locale = 'en-US'): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return '–'
  return date.toLocaleDateString(locale, { month: 'short', day: 'numeric' })
}

/** Case-insensitive "contains" on the file name; an empty query keeps everything. */
export function filterDocuments(docs: DocumentInfo[], query: string): DocumentInfo[] {
  const needle = query.trim().toLowerCase()
  if (needle === '') return docs
  return docs.filter((doc) => doc.filename.toLowerCase().includes(needle))
}

export function totals(docs: DocumentInfo[]): { files: number; chunks: number } {
  return {
    files: docs.length,
    chunks: docs.reduce((sum, doc) => sum + doc.chunks, 0),
  }
}
