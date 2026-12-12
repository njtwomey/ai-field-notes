import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, rug, type Curve } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Figure, type Range } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { splineFeatures } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toArray, toFlat, type TensorLike } from 'omai-engine/tensor'

const PANEL = 260
const NOISE = 0.2
/** Each function's training range, and the true function on it. */
const FUNCTIONS_OF = {
  sine: { range: [0, 2 * Math.PI], f: (x: number) => Math.sin(x) },
  step: { range: [-2, 2], f: (x: number) => (x < 0 ? -1 : 1) },
  bump: { range: [-1, 1], f: (x: number) => Math.exp(-8 * x * x) },
} as const
type Fn = keyof typeof FUNCTIONS_OF
type Encoding = 'raw' | '0' | '1' | '3'
type Placement = 'uniform' | 'quantile'
type Extrapolation = 'constant' | 'continue'

const FUNCTIONS: { value: Fn; label: string }[] = [
  { value: 'sine', label: 'sine' },
  { value: 'step', label: 'step' },
  { value: 'bump', label: 'bump' },
]
const ENCODINGS: { value: Encoding; label: string }[] = [
  { value: 'raw', label: 'raw value' },
  { value: '0', label: 'bins (degree 0)' },
  { value: '1', label: 'piecewise linear (degree 1)' },
  { value: '3', label: 'cubic spline (degree 3)' },
]
const PLACEMENTS: { value: Placement; label: string }[] = [
  { value: 'uniform', label: 'uniform (equal width)' },
  { value: 'quantile', label: 'quantile (equal count)' },
]
const EXTRAPOLATIONS: { value: Extrapolation; label: string }[] = [
  { value: 'constant', label: 'constant' },
  { value: 'continue', label: 'continue' },
]

const TRAIN_N = 120
// The ridge penalty on the summed squared error; omai's alpha scales the per-sample loss, so it is L2 / n.
const L2 = 1e-6
const rmse = (y: readonly number[], fitted: TensorLike) => rootMeanSquaredError(y, fitted).estimate.value
const slot = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** n noisy draws y = f(x) + 0.2 ε at sorted uniform x on the function's training range. */
function noisyDraws(fn: Fn, part: string, n: number) {
  const { range, f } = FUNCTIONS_OF[fn]
  const g = new Generator(keyFromPath(0, 'numeric-encoding', fn, part))
  const x = Array.from(g.uniform([n], range[0], range[1]).data).sort((a, b) => a - b)
  const eps = g.normal([n]).data
  return { x, y: x.map((v, i) => f(v) + NOISE * eps[i]) }
}

/** An axis range that only grows, and restarts when the key changes. */
function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** One number encoded as bins, hat functions or cubic B-splines, and a linear model fitted on the encoding. */
export function NumericEncodingFit() {
  const { values, set } = useParams({
    fn: 'sine' as Fn,
    encoding: '3' as Encoding,
    knots: 8,
    placement: 'uniform' as Placement,
    extrapolation: 'constant' as Extrapolation,
  })
  const { fn, encoding, knots, placement, extrapolation } = values
  const [a, b] = FUNCTIONS_OF[fn].range
  const pad = 0.3 * (b - a)
  const view = useMemo(() => {
    const train = noisyDraws(fn, 'train', TRAIN_N)
    const test = noisyDraws(fn, 'test', 400)
    // The true function on a grid wider than the training range, for the plot.
    const xs = Array.from(toFlat(linspace(a - pad, b + pad, 241)))
    const truth = xs.map(FUNCTIONS_OF[fn].f)
    const column = (v: readonly number[]) => v.map((u) => [u])
    if (encoding === 'raw') {
      const model = linearModel({ alpha: 0 }).fit({ x: column(train.x), y: train.y })
      const decide = (x: readonly number[]) => model.predict(column(x))
      return {
        train,
        xs,
        truth,
        fit: Array.from(toFlat(decide(xs))),
        basis: [] as number[][],
        knotsAt: [] as number[],
        columns: 1,
        trainRmse: rmse(train.y, decide(train.x)),
        testRmse: rmse(test.y, decide(test.x)),
      }
    }
    const degree = Number(encoding)
    const encoder = splineFeatures({
      nKnots: knots,
      degree,
      knots: placement,
      extrapolation,
      includeBias: false,
    }).fit({ x: column(train.x) })
    const full = encoder.params.knots[0] ?? []
    // The base knots: the full knot vector without the degree extra knots added at each end.
    const knotsAt = full.slice(degree, full.length - degree)
    const lo = knotsAt[0] ?? a
    const hi = knotsAt[knotsAt.length - 1] ?? b
    // 'constant' holds every feature at its value at the nearest end of the training range, so the basis is
    // evaluated at the clamped input (omai's own 'constant' extrapolation zeroes degree-0 bins outside the range).
    const encode = (x: readonly number[]) =>
      encoder.transform(column(extrapolation === 'constant' ? x.map((v) => Math.min(hi, Math.max(lo, v))) : x))
    const model = linearModel({ alpha: L2 / TRAIN_N }).fit({ x: encode(train.x), y: train.y })
    const decide = (x: readonly number[]) => model.predict(encode(x))
    const rows = toArray(encode(xs)) as number[][]
    return {
      train,
      xs,
      truth,
      fit: Array.from(toFlat(decide(xs))),
      basis: Array.from({ length: rows[0]?.length ?? 0 }, (_, j) => rows.map((r) => r[j] ?? 0)),
      knotsAt,
      columns: encoder.params.nSplines - 1,
      trainRmse: rmse(train.y, decide(train.x)),
      testRmse: rmse(test.y, decide(test.x)),
    }
  }, [fn, encoding, knots, placement, extrapolation, a, b, pad])
  const yFit = useHeldRange(
    niceRange(padRange(extentOf([...view.train.y, ...view.truth, ...view.fit]) ?? [-1, 1], 0.04)),
    fn,
  )
  const t = useTokens()
  const buildBasis = useCallback(
    (fig: Figure) => {
      const range: Curve[] = [
        {
          x: [a, a, NaN, b, b],
          y: [-0.1, 1.1, NaN, -0.1, 1.1],
          colour: t.muted,
          width: 1,
          opacity: 0.7,
          dash: 'dashed',
        },
      ]
      const features: Curve[] = view.basis.map((c, j) => ({
        name: `feature ${j + 1}`,
        x: view.xs,
        y: c,
        colour: slot(t, j % 8),
        width: 1,
        opacity: 0.45,
      }))
      return cartesian(
        [lines([...features, ...range]), ...(view.knotsAt.length > 0 ? [rug(view.knotsAt, { colour: t.fg })] : [])],
        {
          figure: fig,
          title: 'Features',
          legend: false,
          x: { label: 'x', limits: [a - pad, b + pad] },
          y: { label: 'feature value', limits: [-0.1, 1.1] },
        },
      )
    },
    [view, a, b, pad, t],
  )
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training data', x: view.train.x, y: view.train.y, colour: t.muted }]),
          lines([
            { name: 'true function', x: view.xs, y: view.truth, colour: t.fg, dash: 'dashed' },
            { name: 'fitted', x: view.xs, y: view.fit, colour: t.tab0 },
          ]),
          rug([a, b], { colour: t.muted }),
        ],
        {
          figure: fig,
          title: 'Fit',
          x: { label: 'x', limits: [a - pad, b + pad] },
          y: { label: 'y', limits: yFit },
        },
      ),
    [view, a, b, pad, yFit, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One number, several encodings"
      caption={`Left: the encoding's features as functions of x, on a range 30% wider than the training data (between the dashed lines). Degree 0 B-splines are bin indicators, degree 1 are hat functions (a piecewise-linear encoding) and degree 3 are smooth cubic bumps; ticks mark the knots, and one feature is dropped because the model has an intercept. The raw value has no features to draw. Right: 120 noisy training points (noise standard deviation ${NOISE}), the true function (dashed) and a linear regression fitted on the features. Quantile knots follow the data's density; outside the training range, 'constant' holds every feature at its boundary value and 'continue' extends the end polynomials. The test error is measured inside the training range; ${NOISE} is the best achievable.`}
      controls={
        <>
          <Choice label="true function" value={fn} options={FUNCTIONS} onChange={(v) => set({ fn: v })} />
          <Select label="encoding" value={encoding} options={ENCODINGS} onChange={(v) => set({ encoding: v })} />
          <NumberField
            label="knots"
            value={knots}
            onChange={(v) => set({ knots: v })}
            min={2}
            max={40}
            integer
            ladder={[4, 8, 16]}
          />
          <Choice
            label="knot placement"
            value={placement}
            options={PLACEMENTS}
            onChange={(v) => set({ placement: v })}
          />
          <Choice
            label="outside the training range"
            value={extrapolation}
            options={EXTRAPOLATIONS}
            onChange={(v) => set({ extrapolation: v })}
          />
        </>
      }
      readouts={[
        { label: 'model inputs', value: String(view.columns) },
        { label: 'training RMSE', value: formatNumber(view.trainRmse) },
        { label: 'test RMSE', value: formatNumber(view.testRmse) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildBasis} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildFit} />
      </div>
    </FigureFrame>
  )
}
