import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router'
import { ApiError, checkApiKey, getApiKey, setApiKey } from '../api.ts'

/**
 * Access-key box. "Try the demo" asks the server whether it accepts the key
 * before saving it, so a wrong key is caught here and not on the first question.
 */
export default function KeyBox() {
  const navigate = useNavigate()
  const [value, setValue] = useState('')
  const [saved, setSaved] = useState(() => getApiKey() !== '')
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState('')

  async function submit(event: FormEvent) {
    event.preventDefault()
    setError('')
    const key = value.trim()
    if (key === '') {
      if (saved) navigate('/chat') // a key is already stored: just go in
      else setError('Enter the access key first.')
      return
    }
    setChecking(true)
    try {
      await checkApiKey(key)
      setApiKey(key)
      navigate('/chat')
    } catch (failure) {
      if (failure instanceof ApiError && failure.status === 401) {
        setError('That key was not accepted.')
      } else if (failure instanceof ApiError) {
        setError(failure.message)
      } else {
        setError('Something went wrong. Try again.')
      }
    } finally {
      setChecking(false)
    }
  }

  function clearKey() {
    setApiKey('')
    setSaved(false)
    setValue('')
    setError('')
  }

  return (
    <form className="key-box" onSubmit={(event) => void submit(event)} noValidate>
      <div className="key-row">
        <label className="visually-hidden" htmlFor="access-key">
          Access key
        </label>
        <input
          id="access-key"
          type="password"
          autoComplete="off"
          spellCheck={false}
          placeholder={saved ? 'Key saved in this browser' : 'Enter access key…'}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          aria-invalid={error !== ''}
          aria-describedby="key-note key-error"
        />
        <button type="submit" className="button button-dark" disabled={checking}>
          {checking ? 'Checking…' : 'Try the demo'}
        </button>
      </div>
      <p id="key-error" className="key-error" role="alert">
        {error}
      </p>
      <p id="key-note" className="muted small">
        Free demo · shared access key · key stored only in your browser
        {saved && (
          <>
            {' · '}
            <button type="button" className="link-button" onClick={clearKey}>
              Clear key
            </button>
          </>
        )}
      </p>
    </form>
  )
}
