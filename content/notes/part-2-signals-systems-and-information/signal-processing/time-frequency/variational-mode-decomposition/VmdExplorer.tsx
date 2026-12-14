import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { vmd } from '../_shared/emd'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const N = 512
const MAX_ITER = 150
const TIME = Array.from({ length: N }, (_, n) => n)

type SignalName = 'three' | 'close' | 'noisy'

/** Test signals in cycles per sample. */
function makeSignal(name: SignalName): Float64Array {
  const tone = (f: number, n: number) => Math.cos(2 * Math.PI * f * n)
  if (name === 'close') return Float64Array.from(TIME, (n) => tone(0.1, n) + tone(0.12, n))
  const r = new Generator(5)
  const noise = name === 'noisy' ? 0.4 : 0
  return Float64Array.from(
    TIME,
    (n) => tone(0.02, n) + 0.5 * tone(0.1, n) + 0.3 * tone(0.3, n) + noise * item(r.normal([])),
  )
}

const SIGNALS: { value: SignalName; label: string }[] = [
  { value: 'three', label: 'three tones' },
  { value: 'close', label: 'close tones' },
  { value: 'noisy', label: 'three tones + noise' },
]

/** The palette colour of slot k. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** A tick step of 1, 2 or 5 times a power of ten, the nearest to x. */
const tickStep = (x: number): number => {
  const e = 10 ** Math.floor(Math.log10(x))
  const f = x / e
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e
}

/** One mode on its own small chart. */
function ModePlot({ k, y }: { k: number; y: ArrayLike<number> }) {
  const tokens = useTokens()
  const yy = useMemo(() => Array.from(y), [y])
  // A symmetric range in whole steps of about half the amplitude, ticked at every step: left to itself a chart this
  // short took one tick step wider than the data and labelled only 0.
  const [, top] = useHeldRange([0, Math.max(1e-9, ...yy.map(Math.abs))])
  const step = tickStep(top / 2)
  const reach = Math.ceil(top / step - 1e-9) * step
  const range: [number, number] = [-reach, reach]
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: `mode ${k + 1}`, x: TIME, y: yy, colour: slotColour(tokens, k) }])], {
        figure: fig,
        legend: false,
        x: { limits: [0, N - 1] },
        y: { limits: range, ticks: { interval: step } },
      }),
    [k, yy, range, step, tokens],
  )
  return <ResponsiveChart aspect={360 / 150} narrowAspect={2.4} build={build} />
}

/**
 * VMD iteration by iteration: each mode's spectrum is the residual spectrum through a Wiener-like filter centred on
 * the mode's frequency, and each centre frequency moves to the centre of gravity of its mode's power.
 */
export function VmdExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({ signal: 'three' as SignalName, K: 3, alpha: 2000 })
  const alpha = values.alpha
  const K = values.K
  // The walk-through restarts at the first iteration when an input changes.
  const inputs = `${values.signal}:${K}:${alpha}`
  const walk = usePlayback(MAX_ITER, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [inputs, pause, seek])
  const step = walk.frame
  const iteration = step + 1

  const x = useMemo(() => makeSignal(values.signal), [values.signal])

  // Full run, for the centre-frequency trajectories and the convergence point.
  const full = useMemo(() => vmd(x, { K, alpha, tol: 1e-7, maxIter: MAX_ITER + 1, init: 'uniform' }), [x, K, alpha])
  // State after exactly `iteration` iterations (tolerance 0 disables early stopping).
  const now = useMemo(
    () => vmd(x, { K, alpha, tol: 0, maxIter: iteration + 1, init: 'uniform' }),
    [x, K, alpha, iteration],
  )

  const omega = useMemo(() => now.omega.at(-1) ?? [], [now])

  const buildSpectra = useCallback(
    (fig: Figure) => {
      const peak = Math.max(...now.signalSpectrum)
      const freqs = Array.from(now.freqs)
      const curves: Curve[] = [
        {
          name: '|signal spectrum|',
          x: freqs,
          y: Array.from(now.signalSpectrum, (v) => v / peak),
          colour: tokens.muted,
          width: 1,
          opacity: 0.7,
        },
        ...now.spectra.map((s, k): Curve => ({
          name: `mode ${k + 1}`,
          x: freqs,
          y: Array.from(s, (v) => v / peak),
          colour: slotColour(tokens, k),
        })),
      ]
      // A vertical line at each centre frequency, as one curve broken by NaN.
      const centres: Curve = {
        x: omega.flatMap((o) => [o, o, o]),
        y: omega.flatMap(() => [0, 1, Number.NaN]),
        colour: tokens.muted,
        width: 1,
      }
      return cartesian([lines(curves), lines([centres])], {
        figure: fig,
        x: { label: 'frequency (cycles/sample)', limits: [0, 0.5] },
        y: { limits: [0, 1.05] },
      })
    },
    [now, omega, tokens],
  )

  // Fit the iteration axis to the run, so fast convergence is not squashed against the left edge.
  const span = Math.min(MAX_ITER, Math.max(20, full.iterations + 5, iteration + 2))

  let err = 0
  let energy = 0
  for (let i = 0; i < N; i++) {
    const sum = now.modes.reduce((s, m) => s + m[i], 0)
    err += (x[i] - sum) ** 2
    energy += x[i] ** 2
  }

  const buildTrajectories = useCallback(
    (fig: Figure) => {
      const iterations = Array.from({ length: full.omega.length }, (_, i) => i)
      const curves = Array.from({ length: K }, (_, k): Curve => ({
        name: `$\\omega_{${k + 1}}$`,
        x: iterations,
        y: full.omega.map((o) => o[k]),
        colour: slotColour(tokens, k),
      }))
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'iteration', limits: [0, span] },
        y: { label: 'cycles/sample', limits: [0, 0.5] },
      })
    },
    [full, K, span, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="VMD, one ADMM iteration at a time"
      caption="Top left: the magnitude spectrum of the mirrored signal (grey) and of each mode after the chosen iteration, with a vertical line at each centre frequency. Top right: the centre frequencies over the iterations, starting spread evenly over [0, 0.5); drag the red vertical line to step through them. Bottom: the modes. With the right number of modes the centre frequencies lock onto the tones within a few iterations. Too few modes and a tone is dropped (the widget runs without the reconstruction constraint, $\tau = 0$); too many and a tone is split between two modes. VMD separates the two tones at 0.10 and 0.12 cycles per sample, which EMD returns as one IMF. A small $\alpha$ widens the filters and lets the noise into every mode."
      playback={walk}
      controls={
        <>
          <Choice
            label="signal"
            value={values.signal}
            onChange={(v) => set({ signal: v })}
            options={SIGNALS}
            width="auto"
          />
          <NumberField
            label="modes $K$"
            value={values.K}
            onChange={(v) => set({ K: v })}
            min={1}
            max={5}
            integer
            ladder={[1, 2, 3, 4, 5]}
          />
          <NumberField
            label="bandwidth penalty $\alpha$"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            log
            ladder={[10, 100, 1000, 2000, 10000]}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `iteration ${k + 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'centre frequencies', value: omega.map((o) => o.toFixed(4)).join(', ') },
        {
          label: 'converged after',
          value: full.iterations < MAX_ITER ? `${full.iterations} iterations` : `> ${MAX_ITER} iterations`,
        },
        { label: 'reconstruction error (relative RMS)', value: formatNumber(Math.sqrt(err / energy)) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">spectra after iteration {iteration}</div>
            <ResponsiveChart aspect={1.4} build={buildSpectra} />
          </div>
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">centre frequencies</div>
            <ResponsiveChart
              aspect={1.4}
              build={buildTrajectories}
              overlay={
                <DraggableLine
                  colour={tokens.tab7}
                  axis="x"
                  value={iteration}
                  onChange={(v) => seek(Math.min(MAX_ITER, Math.max(1, Math.round(v))) - 1)}
                  min={1}
                  max={MAX_ITER}
                  step={1}
                  label="iteration"
                />
              }
            />
          </div>
        </div>
        <div className="grid gap-2 sm:grid-cols-2">
          {now.modes.map((m, k) => (
            <div key={k} className="min-w-0">
              <div className="text-center text-xs text-muted-foreground">mode {k + 1}</div>
              <ModePlot k={k} y={m} />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
