import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ceemdan, eemd, emd, type Decomposition } from '../_shared/emd'

const N = 512
const TIME = Array.from({ length: N }, (_, n) => n)
const SHOWN = 4

// A slow sine with two short bursts of a fast one: the classic cause of mode mixing.
const SLOW = Float64Array.from(TIME, (n) => Math.sin(2 * Math.PI * 0.01 * n))
const BURST = Float64Array.from(TIME, (n) =>
  (n > 150 && n < 250) || (n > 380 && n < 420) ? 0.3 * Math.sin(2 * Math.PI * 0.2 * n) : 0,
)
const X = Float64Array.from(TIME, (n) => SLOW[n] + BURST[n])

type Method = 'emd' | 'eemd' | 'ceemdan'

const METHODS: { value: Method; label: string }[] = [
  { value: 'emd', label: 'EMD' },
  { value: 'eemd', label: 'EEMD' },
  { value: 'ceemdan', label: 'CEEMDAN' },
]

const relErr = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let num = 0
  let den = 0
  for (let i = 0; i < b.length; i++) {
    num += (a[i] - b[i]) ** 2
    den += b[i] ** 2
  }
  return Math.sqrt(num / den)
}

/** Index of the IMF closest to a target component, and its relative error. */
function bestMatch(imfs: Float64Array[], target: Float64Array) {
  let best = { index: 0, error: Infinity }
  imfs.forEach((c, index) => {
    const error = relErr(c, target)
    if (error < best.error) best = { index, error }
  })
  return best
}

/** A range that only grows: the union of every range it has been given. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** A trace drawn on a panel: its name, its samples, and whether it is a grey reference line. */
type Trace = { readonly name: string; readonly y: readonly number[]; readonly muted: boolean }

/** One panel of traces on its own small chart, with a y range that only grows. */
function PanelPlot({ traces, aspect }: { traces: readonly Trace[]; aspect: number }) {
  const tokens = useTokens()
  const range = useHeldRange(padRange(extentOf(traces.flatMap((s) => s.y)) ?? [-1, 1], 0.05))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            traces.map((s): Curve =>
              s.muted
                ? { name: s.name, x: TIME, y: s.y, colour: tokens.muted, width: 1, opacity: 0.7 }
                : { name: s.name, x: TIME, y: s.y, colour: tokens.tab0 },
            ),
          ),
        ],
        { figure: fig, x: { limits: [0, N - 1] }, y: { limits: range } },
      ),
    [traces, range, tokens],
  )
  return <ResponsiveChart aspect={aspect} narrowAspect={2.4} build={build} />
}

/**
 * EMD, ensemble EMD and CEEMDAN on an intermittent signal. Plain EMD mixes the bursts and the slow sine in its first
 * IMF; adding noise and averaging over an ensemble separates them.
 */
export function EnsembleExplorer() {
  const { values, set } = useParams({ method: 'eemd' as Method, epsilon: 0.2, trials: 50 })

  const r = useMemo(() => {
    let d: Decomposition
    if (values.method === 'emd') d = emd(X)
    else if (values.method === 'eemd')
      d = eemd(X, { trials: values.trials, epsilon: values.epsilon, maxImfs: 7, seed: 7 })
    else d = ceemdan(X, { trials: values.trials, epsilon: values.epsilon, maxImfs: 7, seed: 7 })
    const recon = Float64Array.from(X, (_, i) => d.imfs.reduce((s, c) => s + c[i], d.residue[i]))
    let rms = 0
    for (let i = 0; i < N; i++) rms += (recon[i] - X[i]) ** 2
    return {
      d,
      burst: bestMatch(d.imfs, BURST),
      slow: bestMatch(d.imfs, SLOW),
      rms: Math.sqrt(rms / N),
    }
  }, [values.method, values.epsilon, values.trials])

  const signal = useMemo((): Trace[] => [{ name: 'x', y: Array.from(X), muted: false }], [])
  const panels = useMemo(
    () =>
      r.d.imfs.slice(0, SHOWN).map((c, i) => {
        const traces: Trace[] = []
        if (i === r.burst.index) traces.push({ name: 'bursts', y: Array.from(BURST), muted: true })
        if (i === r.slow.index) traces.push({ name: 'slow sine', y: Array.from(SLOW), muted: true })
        traces.push({ name: `IMF ${i + 1}`, y: Array.from(c), muted: false })
        return { name: `IMF ${i + 1}`, traces }
      }),
    [r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Noise cures mode mixing"
      caption="The signal is a slow sine plus two short bursts of a fast sine. Grey lines show the true bursts and the true slow sine behind the IMF that matches each best. Plain EMD puts the bursts and pieces of the slow sine into the same first IMF. Ensemble EMD adds white noise of standard deviation ε times the signal's, decomposes each noisy copy with 10 sifts per IMF, and averages; the bursts then stay in one IMF and the slow sine in another. Its reconstruction error is the averaged noise, which falls as one over the square root of the ensemble size. CEEMDAN reconstructs the signal to rounding error."
      controls={
        <>
          <Choice label="method" value={values.method} onChange={(v) => set({ method: v })} options={METHODS} />
          <NumberField
            label="noise level ε"
            value={values.epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0.02}
            max={0.6}
            step={0.02}
          />
          <NumberField
            label="ensemble size"
            value={values.trials}
            onChange={(v) => set({ trials: v })}
            min={10}
            max={100}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'bursts: best IMF, relative error', value: `${r.burst.index + 1}, ${formatNumber(r.burst.error)}` },
        { label: 'slow sine: best IMF, relative error', value: `${r.slow.index + 1}, ${formatNumber(r.slow.error)}` },
        { label: 'reconstruction RMS error', value: r.rms < 1e-12 ? '< 1e-12' : formatNumber(r.rms) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">signal</div>
          <PanelPlot traces={signal} aspect={720 / 150} />
        </div>
        <div className="grid gap-2 sm:grid-cols-2">
          {panels.map((p) => (
            <div key={p.name} className="min-w-0">
              <div className="text-center text-xs text-muted-foreground">{p.name}</div>
              <PanelPlot traces={p.traces} aspect={360 / 150} />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
