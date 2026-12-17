import { Link, NavLink, Route, Routes } from 'react-router'
import WakingBanner from './components/WakingBanner.tsx'
import Chat from './pages/Chat.tsx'
import Documents from './pages/Documents.tsx'
import Landing from './pages/Landing.tsx'
import NotFound from './pages/NotFound.tsx'
import Stats from './pages/Stats.tsx'

const NAV_LINKS = [
  { to: '/', label: 'Home', end: true },
  { to: '/documents', label: 'Documents', end: false },
  { to: '/chat', label: 'Chat', end: false },
  { to: '/stats', label: 'Stats', end: false },
]

export default function App() {
  return (
    <>
      <header className="app-header">
        <Link to="/" className="brand">
          DocChat
        </Link>
        <nav className="nav" aria-label="Main">
          {NAV_LINKS.map((link) => (
            <NavLink key={link.to} to={link.to} end={link.end}>
              {link.label}
            </NavLink>
          ))}
        </nav>
      </header>
      <WakingBanner />
      <main className="page">
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/documents" element={<Documents />} />
          <Route path="/chat" element={<Chat />} />
          <Route path="/stats" element={<Stats />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
    </>
  )
}
