import { useSyncExternalStore } from 'react'
import { isWaking, subscribeWaking } from '../api.ts'

/** Shown while a request has waited more than 5 s (the free host is asleep). */
export default function WakingBanner() {
  const waking = useSyncExternalStore(subscribeWaking, isWaking)
  if (!waking) return null
  return (
    <div className="banner" role="status">
      Waking the server… the free host sleeps when idle, so the first request
      can take up to a minute.
    </div>
  )
}
