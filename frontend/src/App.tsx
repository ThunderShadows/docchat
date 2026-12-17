import { Route, Routes } from 'react-router'
import AppLayout from './components/AppLayout.tsx'
import LandingLayout from './components/LandingLayout.tsx'
import Chat from './pages/Chat.tsx'
import Documents from './pages/Documents.tsx'
import Landing from './pages/Landing.tsx'
import NotFound from './pages/NotFound.tsx'
import Stats from './pages/Stats.tsx'

export default function App() {
  return (
    <Routes>
      <Route element={<LandingLayout />}>
        <Route path="/" element={<Landing />} />
      </Route>
      <Route element={<AppLayout />}>
        <Route path="/documents" element={<Documents />} />
        <Route path="/chat" element={<Chat />} />
        <Route path="/stats" element={<Stats />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
