import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const T = 1000
const NOISE = 0.5
const SMOOTH = 50
const ROUNDS = Array.from({ length: T }, (_, t) => t + 1)
const SLOTS = { none: 4, forget: 0, window: 1 }

type Drift = 'abrupt' | 'gradual' | 'incremental' | 'recurring'

/** The true slope w*_t. For gradual drift the concept of each example is drawn, so the slope is per example. */
function makeStream(drift: Drift, seed: number) {
  const r = new Generator(keyFromPath(0, seed))
  const x: number[] = []
  const y: number[] = []
  const truth: number[] = []
  for (let t = 0; t < T; t++) {
    let w: number
    if (drift === 'abrupt') w = t < 500 ? 1 : -1
    else if (drift === 'incremental') w = t < 300 ? 1 : t > 700 ? -1 : 1 - (2 * (t - 300)) / 400
    else if (drift === 'recurring') w = Math.floor(t / 250) % 2 === 0 ? 1 : -1
    else {
      // Gradual: between rounds 350 and 650 the new concept appears with linearly rising probability.
      const pNew = Math.min(1, Math.max(0, (t - 350) / 300))
      w = item(r.uniform([])) < pNew ? -1 : 1
    }
    const xt = item(r.normal([]))
    x.push(xt)
    y.push(w * xt + NOISE * item(r.normal([])))
    truth.push(w)
  }
  return { x, y, truth }
}

type Fit = { w: number[]; err: number[] }

/** One-dimensional least squares with exponential forgetting λ (λ = 1: no forgetting). Predicts before updating. */
function forgetting(x: number[], y: number[], lambda: number): Fit {
  let a = 1e-3
  let b = 0
  const w: number[] = []
  const err: number[] = []
  for (let t = 0; t < T; t++) {
    const wt = b / a
    w.push(wt)
    err.push((y[t] - wt * x[t]) ** 2)
    a = lambda * a + x[t] * x[t]
    b = lambda * b + x[t] * y[t]
  }
  return { w, err }
}

/** Least squares on the last W examples only. */
function sliding(x: number[], y: number[], width: number): Fit {
  let a = 1e-3
  let b = 0
  const w: number[] = []
  const err: number[] = []
  for (let t = 0; t < T; t++) {
    const wt = b / a
    w.push(wt)
    err.push((y[t] - wt * x[t]) ** 2)
    a += x[t] * x[t]
    b += x[t] * y[t]
    if (t >= width) {
      a -= x[t - width] * x[t - width]
      b -= x[t - width] * y[t - width]
    }
  }
  return { w, err }
}

/** Trailing moving average, so the error curve shows how quickly each learner recovers. */
function smooth(v: number[]): number[] {
  let s = 0
  return v.map((e, i) => {
    s += e
    if (i >= SMOOTH) s -= v[i - SMOOTH]
    return s / Math.min(i + 1, SMOOTH)
  })
}

const mean = (v: number[]) => v.reduce((p, q) => p + q, 0) / v.length

const DRIFTS: { value: Drift; label: string }[] = [
  { value: 'abrupt', label: 'abrupt' },
  { value: 'gradual', label: 'gradual' },
  { value: 'incremental', label: 'incremental' },
  { value: 'recurring', label: 'recurring' },
]

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Palette slot k of the site's tokens (aifn `slot: k`). */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** A linear learner under four kinds of drift, with no forgetting, a forgetting factor, and a sliding window. */
export function DriftFigure() {
  const tokens = useTokens()
  const { values, set } = useParams({ drift: 'abrupt' as Drift, lambda: 0.97, width: 60, seed: 1 })
  const stream = useMemo(() => makeStream(values.drift, values.seed), [values.drift, values.seed])
  const none = useMemo(() => forgetting(stream.x, stream.y, 1), [stream])
  const forget = useMemo(() => forgetting(stream.x, stream.y, values.lambda), [stream, values.lambda])
  const windowed = useMemo(() => sliding(stream.x, stream.y, values.width), [stream, values.width])
  const errors = useMemo(
    () => ({ none: smooth(none.err), forget: smooth(forget.err), windowed: smooth(windowed.err) }),
    [none, forget, windowed],
  )
  const errorRange = useHeldRange(
    niceRange(padRange(extentOf([...errors.none, ...errors.forget, ...errors.windowed, NOISE ** 2]) ?? [0, 1], 0.04)),
  )

  const buildEstimates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true slope', x: ROUNDS, y: stream.truth, colour: tokens.fg, dash: 'dashed' },
            { name: 'no forgetting', x: ROUNDS, y: none.w, colour: slotColour(tokens, SLOTS.none) },
            {
              name: `forgetting λ = ${values.lambda}`,
              x: ROUNDS,
              y: forget.w,
              colour: slotColour(tokens, SLOTS.forget),
            },
            { name: `window W = ${values.width}`, x: ROUNDS, y: windowed.w, colour: slotColour(tokens, SLOTS.window) },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round t', limits: [0, T] },
          y: { label: 'slope estimate', limits: [-1.6, 1.6] },
        },
      ),
    [stream, none, forget, windowed, values.lambda, values.width, tokens],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'no forgetting', x: ROUNDS, y: errors.none, colour: slotColour(tokens, SLOTS.none) },
            { name: 'forgetting', x: ROUNDS, y: errors.forget, colour: slotColour(tokens, SLOTS.forget) },
            { name: 'window', x: ROUNDS, y: errors.windowed, colour: slotColour(tokens, SLOTS.window) },
            {
              name: 'noise floor σ²',
              x: [1, T],
              y: [NOISE ** 2, NOISE ** 2],
              colour: tokens.muted,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round t', limits: [0, T] },
          y: { label: 'squared error (moving average)', limits: errorRange },
        },
      ),
    [errors, errorRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a slope that drifts"
      caption="Each example is y = w*·x + noise, with x standard normal and noise standard deviation 0.5; the learner predicts before it sees y. The true slope w* flips from 1 to −1 abruptly, gradually (examples from the new concept become more frequent), incrementally (w* slides), or recurrently (every 250 rounds). Left: each learner's slope estimate. Right: squared prediction error, averaged over the last 50 rounds. Without forgetting the learner averages both concepts and settles near 0. A forgetting factor λ keeps about 1/(1−λ) examples, a window W keeps exactly W; short memories recover fast but are noisier on stationary stretches."
      controls={
        <>
          <Select label="drift" value={values.drift} options={DRIFTS} onChange={(v) => set({ drift: v })} />
          <NumberField
            label="forgetting factor λ"
            value={values.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.8}
            max={0.999}
            step={0.001}
            format={(v) => v.toFixed(3)}
          />
          <NumberField
            label="window W"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={5}
            max={500}
            step={5}
            integer
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'mean squared error: no forgetting', value: formatNumber(mean(none.err)) },
        { label: 'forgetting', value: formatNumber(mean(forget.err)) },
        { label: 'window', value: formatNumber(mean(windowed.err)) },
        { label: 'effective memory 1/(1−λ)', value: formatNumber(1 / (1 - values.lambda)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildEstimates} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildErrors} />
      </div>
    </FigureFrame>
  )
}
