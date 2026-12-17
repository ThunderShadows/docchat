import { useState } from 'react'
import { Link, Outlet } from 'react-router'
import WakingBanner from './WakingBanner.tsx'

export const GITHUB_URL = 'https://github.com/ThunderShadows/docchat'

/** Marketing header (hamburger on phones) around the landing page. */
export default function LandingLayout() {
  const [open, setOpen] = useState(false)
  const close = () => setOpen(false)

  return (
    <>
      <header className="site-header">
        <Link to="/" className="brand" onClick={close}>
          <span className="logo" aria-hidden="true" />
          DocChat
        </Link>
        <button
          type="button"
          className="menu-toggle"
          aria-expanded={open}
          aria-controls="site-menu"
          aria-label={open ? 'Close menu' : 'Open menu'}
          onClick={() => setOpen((value) => !value)}
        >
          <span aria-hidden="true">{open ? '✕' : '☰'}</span>
        </button>
        <nav
          id="site-menu"
          className={open ? 'site-nav open' : 'site-nav'}
          aria-label="Site"
        >
          <a href="#how" onClick={close}>
            How it works
          </a>
          <a href="#demo" onClick={close}>
            Demo
          </a>
          <a href={GITHUB_URL} target="_blank" rel="noreferrer">
            GitHub
          </a>
          <span className="soon">Write-up · coming soon</span>
          <Link to="/chat" className="button button-dark" onClick={close}>
            Open app
          </Link>
        </nav>
      </header>
      <WakingBanner />
      <Outlet />
    </>
  )
}
