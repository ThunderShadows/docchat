import { describe, expect, it } from 'vitest'
import type { DocumentInfo } from './api.ts'
import {
  MAX_UPLOAD_BYTES,
  filterDocuments,
  formatAdded,
  pagesLabel,
  totals,
  typeLabel,
  validateFile,
} from './upload.ts'

function doc(overrides: Partial<DocumentInfo> = {}): DocumentInfo {
  return {
    id: 1,
    filename: 'handbook.pdf',
    file_type: 'pdf',
    pages: 24,
    chunks: 58,
    created_at: '2026-12-06T09:30:00+00:00',
    ...overrides,
  }
}

describe('validateFile', () => {
  it('accepts pdf, txt and md in any letter case', () => {
    for (const name of ['a.pdf', 'b.txt', 'c.md', 'D.PDF', 'e.Md', 'f.TXT']) {
      expect(validateFile({ name, size: 10 }), name).toBeNull()
    }
  })

  it('rejects other types, including a type hidden inside the name', () => {
    for (const name of ['a.docx', 'b.png', 'notes', 'c.pdf.exe', 'pdf']) {
      expect(validateFile({ name, size: 10 }), name).toMatch(/PDF, \.txt and \.md/)
    }
  })

  it('accepts exactly 10 MB and rejects one byte more', () => {
    expect(validateFile({ name: 'a.pdf', size: MAX_UPLOAD_BYTES })).toBeNull()
    expect(validateFile({ name: 'a.pdf', size: MAX_UPLOAD_BYTES + 1 })).toBe(
      'File is larger than 10 MB.',
    )
  })

  it('reports the type problem first when both are wrong', () => {
    expect(validateFile({ name: 'a.exe', size: MAX_UPLOAD_BYTES + 1 })).toMatch(
      /Only PDF/,
    )
  })
})

describe('table helpers', () => {
  it('shows the page count for PDFs and a dash for text files', () => {
    expect(pagesLabel(doc())).toBe('24')
    expect(pagesLabel(doc({ file_type: 'md', pages: 1 }))).toBe('–')
    expect(pagesLabel(doc({ file_type: 'txt', pages: 1 }))).toBe('–')
  })

  it('upper-cases the type', () => {
    expect(typeLabel('pdf')).toBe('PDF')
    expect(typeLabel('md')).toBe('MD')
  })

  it('formats the added date as a short month and day', () => {
    expect(formatAdded('2026-12-06T12:00:00+00:00')).toBe('Dec 6')
    expect(formatAdded('not a date')).toBe('–')
  })

  it('filters by name, ignoring case and surrounding spaces', () => {
    const docs = [
      doc({ id: 1, filename: 'Employee-Handbook.pdf' }),
      doc({ id: 2, filename: 'faq.txt' }),
    ]

    expect(filterDocuments(docs, 'HANDBOOK').map((d) => d.id)).toEqual([1])
    expect(filterDocuments(docs, '  faq ').map((d) => d.id)).toEqual([2])
    expect(filterDocuments(docs, 'nothing')).toEqual([])
    expect(filterDocuments(docs, '   ')).toEqual(docs)
  })

  it('totals files and chunks, and handles an empty list', () => {
    expect(totals([doc({ chunks: 58 }), doc({ id: 2, chunks: 9 })])).toEqual({
      files: 2,
      chunks: 67,
    })
    expect(totals([])).toEqual({ files: 0, chunks: 0 })
  })
})
