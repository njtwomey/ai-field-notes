/**
 * The bias–variance decomposition by resampling, on omai-engine (`biasVariance`, `lstsq` on `polyvander` designs,
 * `kNeighboursRegressor`; the study is in bias-variance-study.ts): fits to many training sets, their mean against the
 * truth, the decomposition per x, and the totals across complexity (in a worker) with the complexity draggable.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'
import { decompose, GRID, type Sweep, type SweepInput, type Target, trainingSets } from './bias-variance-study'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')
const TARGETS: { value: Target; label: string }[] = [
  { value: 'sine', label: 'sin πx' },
  { value: 'step', label: 'step' },
  { value: 'quadratic', label: 'quadratic' },
  { value: 'wiggly', label: 'wiggly' },
]
type Family = 'polynomial' | 'knn'
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'polynomial', label: 'polynomial least squares' },
  { value: 'knn', label: 'k-nearest-neighbour regression' },
]
const DEGREES = Array.from({ length: 13 }, (_, i) => i)
const KS = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]
const LOW = 1e-3
const HIGH = 10
const clip = (a: readonly number[]) => a.map((v) => Math.max(LOW, Math.min(HIGH, v)))
const EMPTY: Sweep = { values: [], bias2: [], variance: [], error: [], trainError: [] }

/** The value, once it has stopped changing for `ms`: the study runs when a control settles, not on every drag frame. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function BiasVarianceSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    target: 'sine' as Target,
    noise: 0.3,
    n: 30,
    repeats: 200,
    seed: 1,
    family: 'polynomial' as Family,
    degree: 3,
    ridge: 0,
    k: 5,
  })
  const { target, noise, n, repeats, seed, family, degree, ridge, k } = v
  const poly = family === 'polynomial'

  // One model: fitted on the page once the controls settle (a polynomial batch takes milliseconds, k-NN a few hundred).
  const oneInputs = useMemo(
    () => ({ target, noise, n, repeats, seed, poly, degree, ridge, k }),
    [target, noise, n, repeats, seed, poly, degree, ridge, k],
  )
  const oneAt = useSettled(oneInputs)
  const r = useMemo(() => {
    const s = oneAt
    const sets = trainingSets(s.target, s.noise, s.n, s.repeats, s.seed)
    const model = s.poly
      ? ({ kind: 'polynomial', degree: s.degree, ridge: s.ridge } as const)
      : ({ kind: 'knn', k: Math.min(s.k, s.n) } as const)
    return { ...decompose(sets, model, s.target, s.noise), sets }
  }, [oneAt])
  const oneStale = oneAt !== oneInputs

  // The sweep across complexity: every value on the same (at most 200) training sets, in a worker.
  const values = useMemo(() => (poly ? DEGREES : KS.filter((c) => c <= n)), [poly, n])
  const sweepInput = useMemo<SweepInput>(
    () => ({ target, noise, n, repeats: Math.min(repeats, 200), seed, family, values, ridge }),
    [target, noise, n, repeats, seed, family, values, ridge],
  )
  const sweepAt = useSettled(sweepInput)
  const stages = useMemo(
    () => [
      workerStage<unknown, Sweep>({
        name: 'sweeping complexity',
        createWorker: () => new Worker(new URL('./bias-variance.worker.ts', import.meta.url), { type: 'module' }),
        input: (): SweepInput => sweepAt,
      }),
    ],
    [sweepAt],
  )
  const job = useJob<Sweep>({ stages, inputs: [sweepAt] })
  const sw = useLastResult(job.phase === 'done' ? job.result : undefined, EMPTY)
  const sweepStale = job.phase === 'running' || sweepAt !== sweepInput

  const shown = Math.min(20, r.sets.repeats)
  const m = GRID.length
  const complexity = poly ? degree : k
  const setComplexity = (c: number) =>
    poly
      ? set({ degree: Math.max(0, Math.min(12, Math.round(c))) })
      : set({ k: Math.max(1, Math.min(30, Math.round(c))) })
  const noiseLevel = r.totals.noise
  const top = useMemo(() => GRID.map((_, i) => noiseLevel + r.bias2[i] + r.variance[i]), [r, noiseLevel])
  const partRange = useHeldRange(
    niceRange(padRange([0, extentOf(top.filter(Number.isFinite))?.[1] ?? 1], 0.04)),
    `${target}/${noise}/${n}/${family}`,
  )

  const buildFits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            Array.from({ length: shown }, (_, i) => ({
              x: GRID,
              y: Array.from(r.fits.subarray(i * m, (i + 1) * m), (y) => Math.max(-2, Math.min(2, y))),
              colour: t.muted,
              width: 0.8,
              opacity: 0.6,
            })),
          ),
          lines([
            { name: 'mean fit', x: GRID, y: r.mean, colour: t.tab0 },
            { name: 'f', x: GRID, y: r.truth, colour: t.fg, dash: 'dashed' },
          ]),
          points([
            {
              name: 'one training set',
              x: Array.from(r.sets.x.subarray(0, r.sets.n)),
              y: Array.from(r.sets.y.subarray(0, r.sets.n)),
              colour: t.tab1,
              size: 5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'fits to resampled training sets',
          x: { label: 'x', limits: [-1, 1] },
          y: { label: 'y', limits: [-2, 2] },
        },
      ),
    [r, shown, m, t],
  )

  const buildParts = useCallback(
    (fig: Figure) => {
      const base = GRID.map(() => noiseLevel)
      const mid = GRID.map((_, i) => noiseLevel + r.bias2[i])
      return cartesian(
        [
          band([
            { name: 'noise σ²', x: GRID, lower: GRID.map(() => 0), upper: base, colour: t.muted, opacity: 0.3 },
            { name: 'bias²', x: GRID, lower: base, upper: mid, colour: t.tab2, opacity: 0.45 },
            { name: 'variance', x: GRID, lower: mid, upper: top, colour: t.tab3, opacity: 0.45 },
          ]),
          lines([
            { x: GRID, y: mid, colour: t.tab2, width: 1.5 },
            { x: GRID, y: top, colour: t.tab3, width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          title: 'decomposition at each x',
          x: { label: 'x', limits: [-1, 1] },
          y: { label: 'contribution to E(y − ŷ)²', limits: partRange },
        },
      )
    },
    [r, noiseLevel, top, partRange, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'bias²', x: sw.values, y: clip(sw.bias2), colour: t.tab2, markers: true },
            { name: 'variance', x: sw.values, y: clip(sw.variance), colour: t.tab3, markers: true },
            { name: 'expected test error', x: sw.values, y: clip(sw.error), colour: t.tab0, markers: true },
            { name: 'training error', x: sw.values, y: clip(sw.trainError), colour: t.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'across complexity',
          x: {
            label: poly ? 'polynomial degree (complexity →)' : 'neighbours k (← complexity)',
            limits: poly ? [0, 12] : [1, 30],
          },
          y: { label: 'expected error', scale: 'log', limits: [LOW, HIGH] },
        },
      ),
    [sw, poly, t],
  )

  const label = poly ? `degree ${degree}` : `k = ${k}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bias and variance by resampling"
      purpose="Fitting one model to many training sets from the same problem separates its expected error into bias² (how far the average fit is from the truth), variance (how much the fits scatter around their average) and the irreducible noise σ²; more complex models trade the first for the second."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · problem" columns={5}>
            <Select label="regression function" value={target} options={TARGETS} onChange={(c) => set({ target: c })} />
            <NumberField
              label="noise σ"
              value={noise}
              onChange={(c) => set({ noise: c })}
              min={0}
              max={1}
              step={0.05}
            />
            <NumberField
              label="points per training set"
              value={n}
              onChange={(c) => set({ n: c })}
              min={3}
              max={500}
              integer
              ladder={[10, 30, 100]}
            />
            <NumberField
              label="training sets"
              value={repeats}
              onChange={(c) => set({ repeats: c })}
              min={10}
              max={2000}
              integer
              ladder={[50, 200, 500]}
            />
            <NumberField label="seed" value={seed} onChange={(c) => set({ seed: c })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · model" columns={3}>
            <Select label="model" value={family} options={FAMILIES} onChange={(c) => set({ family: c })} />
            {poly ? (
              <>
                <NumberField
                  label="degree"
                  value={degree}
                  onChange={(c) => set({ degree: c })}
                  min={0}
                  max={12}
                  integer
                />
                <NumberField
                  label="ridge λ"
                  value={ridge}
                  onChange={(c) => set({ ridge: c })}
                  min={0}
                  ladder={[0, 1e-3, 1e-2, 1e-1]}
                />
              </>
            ) : (
              <NumberField label="neighbours k" value={k} onChange={(c) => set({ k: c })} min={1} max={30} integer />
            )}
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'model', value: label },
        { label: 'bias²', value: fmt(r.totals.bias2) },
        { label: 'variance', value: fmt(r.totals.variance) },
        { label: 'noise σ²', value: fmt(r.totals.noise) },
        { label: 'expected test error', value: fmt(r.totals.error) },
        { label: 'training error', value: fmt(r.totals.trainError) },
      ]}
      caption="The study (omai-engine biasVariance) draws training sets of n points with x uniform on [−1, 1] and y = f(x) + σε, fits each (lstsq on a polynomial design, or kNeighboursRegressor), and averages over x. Left: 20 of the fits (thin), their mean (blue) and f (dashed ink), with the first training set's points. Middle: bias² and variance at each x, stacked on σ². Right: the sweep across complexity (the same training sets for every value, at most 200 of them), with the training error; drag the marker to change the model on the left. High-degree least-squares fits to 30 random points swing wildly near the ends of the interval, so their variance, and the bias of their mean, explode (values above 10 are clipped)."
    >
      <div className="grid gap-2 md:grid-cols-3">
        <div className="min-w-0" style={{ opacity: oneStale ? 0.6 : 1 }}>
          <ResponsiveChart aspect={1.05} narrowAspect={1.4} build={buildFits} />
        </div>
        <div className="min-w-0" style={{ opacity: oneStale ? 0.6 : 1 }}>
          <ResponsiveChart aspect={1.05} narrowAspect={1.4} build={buildParts} />
        </div>
        <div className="min-w-0" style={{ opacity: sweepStale ? 0.6 : 1 }}>
          <ResponsiveChart
            aspect={1.05}
            narrowAspect={1.4}
            build={buildSweep}
            overlay={
              <DraggableLine
                axis="x"
                value={complexity}
                onChange={setComplexity}
                min={poly ? 0 : 1}
                max={poly ? 12 : 30}
                step={1}
                label={label}
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
