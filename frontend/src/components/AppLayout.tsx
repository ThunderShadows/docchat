import { Link, NavLink, Outlet, useLocation } from 'react-router'
import { getApiKey } from '../api.ts'
import WakingBanner from './WakingBanner.tsx'

const NAV_LINKS = [
  { to: '/chat', label: 'Chat' },
  { to: '/documents', label: 'Documents' },
  { to: '/stats', label: 'Stats' },
]

/** In-app screens: the app nav, the waking banner and a centred page column. */
export default function AppLayout() {
  useLocation() // re-render on navigation so the key indicator stays current
  const hasKey = getApiKey() !== ''

  return (
    <>
      <header className="app-header">
        <Link to="/" className="brand">
          <span className="logo" aria-hidden="true" />
          DocChat
        </Link>
        <nav className="nav" aria-label="App">
          {NAV_LINKS.map((link) => (
            <NavLink key={link.to} to={link.to}>
              {link.label}
            </NavLink>
          ))}
        </nav>
        {hasKey ? (
          <span className="chip key-chip" title="An access key is stored in this browser">
            Access key ✓
          </span>
        ) : (
          <Link to="/" className="chip key-chip">
            Add access key
          </Link>
        )}
      </header>
      <WakingBanner />
      <main className="page">
        <Outlet />
      </main>
    </>
  )
}
