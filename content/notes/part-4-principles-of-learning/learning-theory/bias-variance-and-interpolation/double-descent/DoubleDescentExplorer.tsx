import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { FeatureKind, StudyInput, StudyResult } from '../_shared/double-descent.stage'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

type Kind = FeatureKind
const FEATURE_KINDS: { value: Kind; label: string }[] = [
  { value: 'relu', label: 'Random ReLU features' },
  { value: 'fourier', label: 'Random Fourier features' },
]
const OPENING_INDEX = 12
/** aifn's hold: 'initial': the p axis keeps the range of the opening sweep, 1 to 6n at n = 40. */
const P_RANGE: [number, number] = [1, 240]
const SLICE = 101
const NONE: StudyResult = {
  features: [],
  testError: [],
  trainError: [],
  weightNorm: [],
  slice: { t: [], truth: [], fits: [] },
}

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The index of the feature count nearest to p. */
const nearestIndex = (features: readonly number[], p: number) =>
  features.reduce((best, f, i) => (Math.abs(f - p) < Math.abs(features[best] - p) ? i : best), 0)

export function DoubleDescentExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ n: 40, kind: 'relu' as Kind, ridge: 0 })
  const { n, kind, ridge } = values

  const seed = 6
  const dimension = 8
  const noise = 0.3
  const repeats = 6

  // The study runs in the stage worker; the last result stays drawn (faded) while a new one runs.
  const stages = useMemo(
    () => [
      contentStage<undefined, StudyResult>({
        name: 'fitting',
        module: 'bias-variance-and-interpolation/_shared/double-descent',
        fn: 'doubleDescentStudy',
        input: (): StudyInput => ({ n, dimension, noise, kind, ridge, repeats, test: 600, slice: SLICE, seed }),
      }),
    ],
    [n, kind, ridge],
  )
  const job = useJob<StudyResult>({ stages, inputs: [n, kind, ridge] })
  const res = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running' || res === NONE

  // The sweep over feature counts is the one source of truth for the selected p; it opens at the 13th count.
  const count = res.features.length
  const sweep = usePlayback(Math.max(1, count), { fps: 60 })
  const { seek } = sweep
  // The sweep opens at the 13th feature count, once the first study has arrived.
  const opened = useRef(false)
  useEffect(() => {
    if (opened.current || count === 0) return
    opened.current = true
    seek(OPENING_INDEX)
  }, [seek, count])
  const at = Math.max(0, Math.min(sweep.frame, count - 1))
  const currentP = res.features[at] ?? NaN
  const select = (p: number) => seek(nearestIndex(res.features, p))
  const errTop = count > 0 ? Math.min(2.5, Math.max(...res.testError) * 1.1) : 2.5
  const opacity = stale ? 0.4 : 1

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'test error', x: res.features, y: res.testError, colour: t.tab0, width: 2, opacity },
            {
              name: 'train error',
              x: res.features,
              y: res.trainError,
              colour: t.tab1,
              width: 2,
              opacity,
              dash: 'dashed',
            },
            {
              name: 'interpolation threshold ($p = n$)',
              x: [n, n],
              y: [0, 3],
              colour: t.fg,
              width: 1,
              opacity: 0.45,
              dash: 'dashed',
            },
          ]),
          ...(count > 0
            ? [points([{ name: 'selected $p$', x: [currentP], y: [res.testError[at]], colour: t.tab0, size: 8 }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'parameters $p$ (number of features)', limits: P_RANGE },
          y: { label: 'mean squared error', limits: [0, errTop] },
        },
      ),
    [res, n, count, currentP, at, errTop, opacity, t],
  )
  const buildSlice = useCallback(
    (fig: Figure) => {
      const sliceX = res.slice.t
      return cartesian(
        [
          lines([
            {
              name: 'true function',
              x: sliceX,
              y: res.slice.truth,
              colour: t.muted,
              width: 1.5,
              opacity: 0.7,
            },
            {
              name: 'fitted slice',
              x: sliceX,
              y: res.slice.fits.slice(at * SLICE, (at + 1) * SLICE),
              colour: t.tab0,
              width: 2,
              opacity,
            },
          ]),
        ],
        { figure: fig, x: { label: 'slice direction $t$' }, y: { label: '$f(x)$', limits: [-3, 3] } },
      )
    },
    [res, at, opacity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Double descent in random features regression"
      purpose="As the number of random features p crosses the sample size n, test error spikes at the interpolation threshold (p = n) where the model is forced to fit training noise. Past the threshold, minimum-norm interpolation becomes smoother, and test error descends again."
      playback={sweep}
      controls={
        <>
          <NumberField
            label="Sample size $n$"
            value={n}
            onChange={(v) => {
              set({ n: v })
              seek(10)
            }}
            min={20}
            max={80}
            step={10}
            integer
            ladder={[30, 40, 60]}
          />
          <Select label="Feature type" options={FEATURE_KINDS} value={kind} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="Ridge penalty $\lambda$"
            value={ridge}
            onChange={(v) => set({ ridge: v })}
            min={0}
            max={0.1}
            step={0.001}
            ladder={[0, 0.001, 0.01, 0.05]}
          />
          <NumberField
            label="Current $p$"
            value={currentP}
            onChange={select}
            min={res.features[0] ?? 1}
            max={res.features[count - 1] ?? 6 * n}
            step={1}
            integer
            ladder={[n / 2, n, n * 2, n * 4]}
          />
          <div className="w-full">
            <Player controller={sweep} stamp={(f) => `Sweep features p = ${res.features[f] ?? '—'}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'Parameters p', value: count > 0 ? String(currentP) : '—' },
        {
          label: 'Regime',
          value:
            currentP < n ? 'Under-parameterised' : currentP === n ? 'Interpolation threshold' : 'Over-parameterised',
        },
        { label: 'Test MSE', value: fmt(res.testError[at]) },
        { label: 'Train MSE', value: fmt(res.trainError[at]) },
        { label: 'Weight norm ‖w‖', value: fmt(res.weightNorm[at]) },
      ]}
      caption="Left: test error (blue, solid) and training error (orange, dashed) across model capacity $p$, with a dashed vertical guide at $p = n$. Right: cross-section of the true function (grey) and the fitted function (blue) along a one-dimensional slice. Drag the $p$ line or play the sweep over $p$. Near $p = n$, the weights grow large to interpolate the noise; for $p \gg n$, the minimum-norm solution settles into a smooth interpolant."
    >
      <div className="grid gap-4 md:grid-cols-[1.1fr_1fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={380 / 280}
          narrowBelow={560}
          build={buildError}
          overlay={<DraggableLine colour={t.tab2} axis="x" value={currentP} onChange={select} label="$p$" />}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={345 / 280}
          narrowBelow={560}
          build={buildSlice}
        />
      </div>
    </FigureFrame>
  )
}
