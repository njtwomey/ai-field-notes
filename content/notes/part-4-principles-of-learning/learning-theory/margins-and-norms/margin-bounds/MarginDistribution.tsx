import { useCallback, useEffect, useMemo, useState } from 'react'
import { gaussianClasses } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { ecdf } from 'omai-engine/stats'
import { linearSvc } from 'omai-engine/svm'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const TEST = 4000
const BOX = 4
const MEANS = [
  [-1, -0.5],
  [1, 0.5],
]

/** The smallest C that omai's linearSvc accepts. */
const MIN_C = 0.01

/**
 * The weight vector of a hinge-loss linear SVM without offset, by omai's linearSvc (dual coordinate descent). Below
 * MIN_C the fit is made at MIN_C on inputs scaled by s = √(C / MIN_C): the objective ½‖w‖² + C Σ max(0, 1 − y wᵀx) is
 * unchanged under x → s x, w → w / s, C → C / s², so the weights are the same up to the factor s, and the normalised
 * margins only need their direction.
 */
function svmDirection(rows: number[][], labels: number[], C: number): [number, number] {
  const s = C < MIN_C ? Math.sqrt(C / MIN_C) : 1
  const x = s === 1 ? rows : rows.map((r) => [s * r[0], s * r[1]])
  const fitted = linearSvc
    .with({ C: Math.max(C, MIN_C), loss: 'hinge', fitIntercept: false, tol: 1e-6 })
    .fit({ x, y: labels })
  const [w0, w1] = fitted.params.coef[0]
  return [w0, w1]
}

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/** The steps of an empirical CDF as a polyline: a riser at each distinct value. */
function steps(values: number[], probabilities: number[]) {
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < values.length; i++) {
    x.push(values[i], values[i])
    y.push(i === 0 ? 0 : probabilities[i - 1], probabilities[i])
  }
  return { x, y }
}

/** A line {x : u·x = c} with ‖u‖ = 1, as a segment long enough to cross the plotting box. */
function line(u: [number, number], c: number) {
  const L = 2 * BOX
  return {
    x: [c * u[0] - L * u[1], c * u[0] + L * u[1]],
    y: [c * u[1] + L * u[0], c * u[1] - L * u[0]],
  }
}

/** The value, once it has stopped changing for `ms`: the fit runs when a control settles, not on every drag frame. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** The fit, the margins and their distributions for one setting. */
function study(separation: number, C: number, m: number, seed: number) {
  const draw = (part: string, n: number) =>
    gaussianClasses(keyFromPath(0, 'margin-bounds', seed, part), { means: MEANS, separation, n }).data
  const train = draw('train', m)
  const test = draw('test', TEST)
  const rows = toArray(train.x) as number[][]
  const testRows = toArray(test.x) as number[][]
  const trainY = toFlat(train.y)
  const testY = toFlat(test.y)
  const w = svmDirection(rows, trainY, C)
  const norm = Math.hypot(w[0], w[1])
  const radius = Math.max(...rows.map((r) => Math.hypot(r[0], r[1])))
  const normalise = (points: number[][], labels: number[]) =>
    points.map((p, i) => ((2 * labels[i] - 1) * (w[0] * p[0] + w[1] * p[1])) / (norm * radius))
  const trainMargins = normalise(rows, trainY)
  const testMargins = normalise(testRows, testY)
  const trainCdf = ecdf(trainMargins)
  const testCdf = ecdf(testMargins)
  return {
    rows,
    trainY,
    trainMargins,
    testMargins,
    u: [w[0] / norm, w[1] / norm] as [number, number],
    radius,
    trainCurve: steps(toFlat(trainCdf.quantiles), toFlat(trainCdf.probabilities)),
    testCurve: steps(toFlat(testCdf.quantiles), toFlat(testCdf.probabilities)),
    testError: toFlat(testCdf.evaluate([0]))[0],
    trainError: toFlat(trainCdf.evaluate([0]))[0],
    smallest: Math.min(...trainMargins),
  }
}

/**
 * A linear SVM without offset on two Gaussian classes. The normalised training margins y wᵀx / (‖w‖ X) form a
 * distribution; the margin bound reads it at a scale γ and pays a capacity term in 1/γ. The test error is the test
 * distribution at 0.
 */
export function MarginDistribution() {
  const tk = useTokens()
  const { values, set } = useParams({ separation: 5, C: 10, m: 1000, gamma: 0.15, seed: 1 })
  const { separation, C, m, gamma, seed } = values
  const latest = useMemo(() => ({ separation, C, m, seed }), [separation, C, m, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const r = useMemo(() => study(settled.separation, settled.C, settled.m, settled.seed), [settled])
  const inside = useMemo(() => r.trainMargins.map((v) => v < gamma), [r, gamma])
  const marginLoss = inside.filter(Boolean).length / r.trainMargins.length

  const buildPoints = useCallback(
    (fig: Figure) => {
      const outsideOf = (c: number) => r.rows.filter((_, i) => !inside[i] && r.trainY[i] === c)
      const insideRows = r.rows.filter((_, i) => inside[i])
      const boundary = line(r.u, 0)
      const upper = line(r.u, gamma * r.radius)
      const lower = line(r.u, -gamma * r.radius)
      const sets = [0, 1].flatMap((c) => {
        const rows = outsideOf(c)
        return rows.length > 0
          ? [
              {
                name: c === 0 ? 'class −1' : 'class +1',
                x: rows.map((p) => p[0]),
                y: rows.map((p) => p[1]),
                colour: c === 0 ? tk.tab0 : tk.tab1,
                symbol: c === 0 ? 'circle' : 'rect',
                size: 5,
                opacity: 0.75,
              },
            ]
          : []
      })
      return cartesian(
        [
          ...(sets.length > 0 ? [points(sets)] : []),
          ...(insideRows.length > 0
            ? [
                points([
                  {
                    name: 'margin below γ',
                    x: insideRows.map((p) => p[0]),
                    y: insideRows.map((p) => p[1]),
                    colour: tk.fg,
                    size: 10,
                    symbol: 'diamond',
                  },
                ]),
              ]
            : []),
          lines([
            { name: 'boundary wᵀx = 0', ...boundary, colour: tk.fg, width: 2, opacity: stale ? 0.4 : 1 },
            { name: 'margin γX', ...upper, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'margin γX', ...lower, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'training points and the γ band',
          aspect: 'equal',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      )
    },
    [r, inside, gamma, stale, tk],
  )
  const buildMargins = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: 0, label: '0' }] }, { colour: tk.muted, dash: 'dashed' }),
          lines([
            {
              name: 'training margins',
              x: r.trainCurve.x,
              y: r.trainCurve.y,
              colour: tk.fg,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
            { name: 'test margins', x: r.testCurve.x, y: r.testCurve.y, colour: tk.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: 'margin distributions',
          x: { label: 'normalised margin y wᵀx / (‖w‖ X)', limits: [-0.6, 1] },
          y: { label: 'fraction of points with margin ≤ value', limits: [0, 1] },
        },
      ),
    [r, stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The training margin distribution"
      purpose="A margin bound reads the training margins at a scale γ: the points with margin below γ count as errors, and the capacity term falls like X/(γ√m). The test error is the test distribution at margin 0."
      controls={
        <>
          <NumberField
            label="class separation d′"
            value={separation}
            onChange={(v) => set({ separation: v })}
            min={1}
            max={6}
            step={0.1}
          />
          <NumberField
            label="SVM penalty C"
            value={C}
            onChange={(v) => set({ C: v })}
            min={0.001}
            max={1000}
            log
            ladder={[0.001, 0.01, 0.1, 1, 10, 100]}
            slider={false}
          />
          <NumberField
            label="training points m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={20}
            max={2000}
            integer
            ladder={[50, 200, 1000]}
            slider={false}
          />
          <NumberField
            label="margin scale γ"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.01}
            max={0.5}
            step={0.005}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={9999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'margin loss R̂_γ at γ', value: fmt(marginLoss) },
        { label: 'training error', value: fmt(r.trainError) },
        { label: 'test error', value: fmt(r.testError) },
        { label: 'smallest training margin', value: fmt(r.smallest) },
        { label: 'data radius X', value: fmt(r.radius) },
      ]}
      caption="A linear SVM without offset (aifn linearSvm, dual coordinate descent) on two Gaussian classes whose means are d′ standard deviations apart, tested on 4,000 fresh points. Left: the training points, the boundary wᵀx = 0 (ink) and the band of normalised margin γ either side of it (dashed); the points inside the band, marked in ink, are the margin errors. Right: the cumulative distribution of the normalised margins y wᵀx/(‖w‖X), with X the largest training input norm, for the training points (ink) and the test points. Drag the vertical line to move γ; its height on the ink curve is R̂_γ, and the test curve at 0 is the test error. At the opening values (d′ = 5, m = 1,000, γ = 0.15) R̂_γ is 0.046 and the test error 0.008. The margin bound adds 4X/(γ√m) on the normalised scale, 4/(0.15 × √1,000) ≈ 0.84, so it is close to vacuous: the largest input norm X ≈ 5.5 makes every normalised margin small. Reaching a capacity term of 0.1 at γ = 0.15 would take about 71,000 points. Lower d′ to 3 so that the classes overlap: the test error rises to 0.063, the margin loss at γ = 0.15 to 0.22, and even γ = 0.05 leaves a margin loss of 0.11. Changing C moves the boundary little here; it matters more when few points are near the boundary."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPoints} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildMargins}
          overlay={
            <DraggableLine
              axis="x"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.01}
              max={0.5}
              step={0.005}
              label="γ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
