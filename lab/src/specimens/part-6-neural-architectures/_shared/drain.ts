/** Drains a generator that yields its progress (0 … 1) and returns its result, relaying the progress (worker side). */
export function drain<R>(g: Generator<number, R>, progress: (fraction: number) => void): R {
  for (;;) {
    const r = g.next()
    if (r.done) return r.value
    progress(r.value)
  }
}
