import { Link, NavLink, Outlet } from 'react-router'
import WakingBanner from './WakingBanner.tsx'

const NAV_LINKS = [
  { to: '/documents', label: 'Documents' },
  { to: '/chat', label: 'Chat' },
  { to: '/stats', label: 'Stats' },
]

/** In-app screens: the app nav, the waking banner and a centred page column. */
export default function AppLayout() {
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
      </header>
      <WakingBanner />
      <main className="page">
        <Outlet />
      </main>
    </>
  )
}
