import KeyBox from '../components/KeyBox.tsx'
import { GITHUB_URL, WRITEUP_URL } from '../components/LandingLayout.tsx'
import PreviewCard from '../components/PreviewCard.tsx'

const FEATURES = [
  {
    title: '1. Upload',
    text: 'Add a PDF, .txt or .md file. It is split into passages and indexed. Duplicates are ignored.',
  },
  {
    title: '2. Ask',
    text: 'Type a question. The answer streams in word by word.',
  },
  {
    title: '3. Verify',
    text: 'Every answer cites the file, page and snippet it used.',
  },
]

const STACK = [
  'Python + FastAPI',
  'Postgres + pgvector',
  'Gemini embeddings',
  'Grok chat · Gemini fallback',
  'React',
]

export default function Landing() {
  return (
    <div className="landing">
      <section className="hero" id="demo">
        <div className="hero-copy">
          <span className="badge">Open-source RAG demo</span>
          <h1>
            Ask your documents.
            <br />
            Get answers with sources.
          </h1>
          <p className="lead">
            Upload a PDF, text or Markdown file. DocChat finds the right
            passages, streams the answer, and shows the exact file and page it
            used.
          </p>
          <KeyBox />
          <div className="hero-links">
            <a
              className="button button-outline"
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
            >
              View on GitHub
            </a>
            <a
              className="button button-outline"
              href={WRITEUP_URL}
              target="_blank"
              rel="noreferrer"
            >
              Read the write-up
            </a>
          </div>
        </div>
        <PreviewCard />
      </section>

      <section className="features" id="how" aria-label="How it works">
        {FEATURES.map((feature) => (
          <article className="card" key={feature.title}>
            <h2>{feature.title}</h2>
            <p className="muted">{feature.text}</p>
          </article>
        ))}
        <article className="card card-dashed">
          <h2>No answer? It says so.</h2>
          <p className="muted">
            If your documents don’t cover the question, it won’t guess:
          </p>
          <p className="quote">“I don't know — that isn't covered in your documents.”</p>
        </article>
      </section>

      <section className="built-with" aria-label="Built with">
        <h2 className="eyebrow">Built with</h2>
        <ul className="stack">
          {STACK.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <footer className="site-footer">
        <p>
          <strong>Built by S G Sumanth</strong>
          <span className="muted"> · Python · FastAPI · pgvector · React</span>
        </p>
        <nav aria-label="Footer">
          <a href={GITHUB_URL} target="_blank" rel="noreferrer">
            GitHub
          </a>
          <a href={WRITEUP_URL} target="_blank" rel="noreferrer">
            Write-up
          </a>
          <span className="soon">Contact · soon</span>
        </nav>
      </footer>
    </div>
  )
}
