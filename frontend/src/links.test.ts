import { describe, expect, it } from 'vitest'
import { GITHUB_URL, WRITEUP_URL } from './components/LandingLayout.tsx'

describe('public links on the landing page', () => {
  it('points the write-up at the published dev.to article over https', () => {
    const url = new URL(WRITEUP_URL)
    expect(url.protocol).toBe('https:')
    expect(url.hostname).toBe('dev.to')
    expect(url.pathname.split('/').filter(Boolean)).toHaveLength(2)
  })

  it('points GitHub at the repository over https', () => {
    const url = new URL(GITHUB_URL)
    expect(url.protocol).toBe('https:')
    expect(url.hostname).toBe('github.com')
  })

  it('has no placeholder text in either link', () => {
    for (const link of [GITHUB_URL, WRITEUP_URL]) {
      expect(link).not.toMatch(/\[|\]|\s|example\.com|todo/i)
    }
  })
})
