/** A static example of an answer with citations. Not a real call, not a measurement. */
export default function PreviewCard() {
  return (
    <section className="preview" aria-label="Example answer">
      <div className="preview-top">
        <strong>Preview · example</strong>
        <span className="chip">employee-handbook.pdf</span>
      </div>
      <p className="bubble-question">How many days do I have to return an item?</p>
      <p className="bubble-answer">
        You have <strong>30 days</strong> from delivery to return an item{' '}
        <span className="cite">1</span>. Refunds take 5–7 days{' '}
        <span className="cite">2</span>
        <span className="cursor" aria-hidden="true" />
      </p>
      <div className="chips">
        <span className="chip">[1] handbook.pdf p.3</span>
        <span className="chip">[2] handbook.pdf p.4</span>
      </div>
      <div className="votes" aria-hidden="true">
        <span className="vote">👍</span>
        <span className="vote">👎</span>
      </div>
    </section>
  )
}
