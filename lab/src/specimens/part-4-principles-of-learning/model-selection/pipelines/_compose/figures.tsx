/**
 * Pipelines on omai-engine's learn toolkit: a pipeline of a scaler, polynomial features, a second scaler and a
 * logistic regression, shown as each step sees the data; and a regression fitted to g(y) whose Gaussian predictive is
 * pushed back through g⁻¹ (omai-engine/dists' transformed distributions).
 */
import { useCallback, useMemo } from 'react'
import { band, cartesian, contours, heatmap, lines, points, polygons, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { bijectors, type Distribution } from 'omai-engine/dists'
import { transformed } from 'omai-engine/dists/compose'
import { pipeline } from 'omai-engine/learn'
import { polynomialFeatures, standardScaler } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { accuracyScore, logLoss } from 'omai-engine/metrics'
import { keyFromPath, normal } from 'omai-engine/random'
import { boxcox } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue, StateTree } from '@lab/views'

type Tok = ReturnType<typeof useTokens>
const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
const sdOf = (v: readonly number[]) => {
  const m = v.reduce((a, b) => a + b, 0) / v.length
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length)
}
const sd3 = (v: number) => formatValue(Number(v.toPrecision(3)))
/** The rows of a tensor as plain arrays. */
const rowsOf = (v: Parameters<typeof toArray>[0]) => toArray(v) as number[][]

// ---------------------------------------------------------------------------------------------------------------------

type Stage = 'input' | 'scaled' | 'features' | 'rescaled' | 'model'
const STAGES: readonly { value: Stage; label: string }[] = [
  { value: 'input', label: 'raw input' },
  { value: 'scaled', label: '1 · standardScaler' },
  { value: 'features', label: '2 · polynomialFeatures' },
  { value: 'rescaled', label: '3 · standardScaler (of the features)' },
  { value: 'model', label: '4 · logistic regression' },
]
/** The pipeline's step names, in order (the stage that shows each step's fitted state). */
const STEP_NAMES = ['scaler', 'features', 'rescaler', 'model'] as const
const CLASS_NAMES = ['class 0', 'class 1']

/**
 * Two classes on raw scales far from unit (x₀ around 5 with sd 3, x₁ around 10 with sd 0.5), separated by a parabola
 * in standardised units: class 1 when u² + v + noise > 0.8.
 */
function parabolaData(n: number) {
  const draw = (name: string) => toFlat(normal(keyFromPath(0, 'lab', 'pipeline-steps', name), [n]))
  const u = draw('u')
  const v = draw('v')
  const e = draw('e')
  return {
    x: u.map((a, i) => [5 + 3 * a, 10 + 0.5 * v[i]]),
    y: u.map((a, i) => (a * a + v[i] + 0.4 * e[i] > 0.8 ? 1 : 0)),
  }
}

/** One point set per class (blue class 0, orange class 1). */
function classPoints(t: Tok, x: readonly number[], y: readonly number[], labels: readonly number[]) {
  return points(
    [0, 1].map((c) => {
      const idx = labels.flatMap((l, i) => (l === c ? [i] : []))
      return {
        name: CLASS_NAMES[c],
        x: idx.map((i) => x[i]),
        y: idx.map((i) => y[i]),
        colour: c === 0 ? t.tab0 : t.tab1,
        size: 6,
      }
    }),
  )
}

export function PipelineStepsSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ degree: 2, l2: 0.1, stage: 'input' as Stage, boundary: true as boolean })
  const { degree, l2, stage } = values
  const data = useMemo(() => parabolaData(150), [])
  const model = useMemo(
    () =>
      // Standardised again after the expansion: x₀⁴ and x₀ differ by orders of magnitude in spread, and an L2 penalty
      // (and Newton's conditioning) would otherwise treat the features very unequally. omai's alpha penalises the
      // mean deviance, so l2 (on the summed log loss) is alpha · n.
      pipeline([
        ['scaler', standardScaler()],
        ['features', polynomialFeatures({ degree, includeBias: false })],
        ['rescaler', standardScaler()],
        ['model', linearModel({ family: 'binomial', alpha: l2 / data.y.length })],
      ]).fit(data),
    [data, degree, l2],
  )
  const scores = useMemo(() => {
    const proba = model.predictProba?.(data.x)
    if (!proba) return { accuracy: Number.NaN, logLoss: Number.NaN }
    const p1 = toFlat(proba).filter((_, i) => i % 2 === 1)
    return {
      accuracy: accuracyScore(
        data.y,
        p1.map((p) => (p > 0.5 ? 1 : 0)),
      ).estimate.value,
      logLoss: logLoss(data.y, rowsOf(proba)).estimate.value,
    }
  }, [model, data])
  // The probability field covers the data with a margin, so every point sits on it.
  const [xs, ys] = useMemo(() => {
    const span = (k: 0 | 1, n: number) => {
      const v = data.x.map((r) => r[k])
      const [lo, hi] = [Math.min(...v), Math.max(...v)]
      const pad = 0.08 * (hi - lo)
      return grid(lo - pad, hi + pad, n)
    }
    return [span(0, 90), span(1, 60)]
  }, [data])
  const names = useMemo(() => model.namedSteps['features']?.featureNamesOut?.(['x₀', 'x₁']) ?? [], [model])
  const view = useMemo(() => {
    const out = model.intermediate(data.x)
    if (stage === 'input' || stage === 'scaled') {
      const rows = stage === 'input' ? data.x : rowsOf(out['scaler'] ?? data.x)
      const x = rows.map((r) => r[0])
      const y = rows.map((r) => r[1])
      return { kind: 'scatter' as const, x, y, sd: [sdOf(x), sdOf(y)] }
    }
    if (stage === 'features' || stage === 'rescaled') {
      const rows = rowsOf(out[stage === 'features' ? 'features' : 'rescaler'] ?? data.x)
        .slice(0, 40)
        .reverse()
      return { kind: 'matrix' as const, z: rows }
    }
    // The model: P(y = 1 | x) over a grid of raw inputs, through the whole pipeline.
    const at = ys.flatMap((b) => xs.map((a) => [a, b]))
    const proba = model.predictProba ? toFlat(model.predictProba(at)) : []
    const p = Array.from({ length: at.length }, (_, k) => proba[2 * k + 1] ?? Number.NaN)
    return {
      kind: 'probability' as const,
      z: ys.map((_, i) => p.slice(i * xs.length, (i + 1) * xs.length)),
      x: data.x.map((r) => r[0]),
      y: data.x.map((r) => r[1]),
    }
  }, [model, data, stage, xs, ys])
  const stepIndex = { input: -1, scaled: 0, features: 1, rescaled: 2, model: 3 }[stage]
  const raw = stage === 'input' || stage === 'model'
  // Each axis fits its own data (equal units flatten the raw cloud into a band, x₀ spanning six times x₁); the label
  // states the axis's sd, so the scales the scaler removes are read off the labels.
  const sdLabel = (k: 0 | 1) => (view.kind === 'scatter' ? ` (sd ${sd3(view.sd[k])})` : '')
  const build = useCallback(
    (fig: Figure) => {
      if (view.kind === 'matrix') {
        const m = Math.max(1e-9, ...view.z.flat().map(Math.abs))
        const cols = view.z[0]?.length ?? 1
        return cartesian(
          [
            heatmap(view.z, {
              x: Array.from({ length: cols }, (_, j) => j),
              y: view.z.map((_, i) => i),
              smooth: 'cells',
              ramp: 'rdbu',
              centre: 0,
              range: [-m, m],
              label: 'feature value',
            }),
          ],
          {
            figure: fig,
            x: {
              label: 'feature',
              limits: [-0.5, cols - 0.5],
              ticks: { interval: 1 },
              format: (v) => (Number.isInteger(v) ? (names[v] ?? '') : ''),
            },
            y: {
              label: 'row (first 40, top first)',
              limits: [-0.5, view.z.length - 0.5],
              format: (v) => (Number.isInteger(v) ? String(view.z.length - 1 - v) : ''),
            },
          },
        )
      }
      const layers: Layer[] =
        view.kind === 'probability'
          ? [
              heatmap(view.z, { x: xs, y: ys, ramp: 'rdbu', range: [0, 1], label: 'P(y = 1 | x)' }),
              ...(values.boundary
                ? [contours(view.z, { x: xs, y: ys, levels: [0.5], colour: t.fg, width: 1.5, labels: false })]
                : []),
              classPoints(t, view.x, view.y, data.y),
            ]
          : [classPoints(t, view.x, view.y, data.y)]
      return cartesian(layers, {
        figure: fig,
        x: {
          label: `${raw ? 'x₀' : 'x₀ standardised'}${sdLabel(0)}`,
          ...(view.kind === 'probability' ? { limits: [xs[0], xs[xs.length - 1]] as [number, number] } : {}),
        },
        y: {
          label: `${raw ? 'x₁' : 'x₁ standardised'}${sdLabel(1)}`,
          ...(view.kind === 'probability' ? { limits: [ys[0], ys[ys.length - 1]] as [number, number] } : {}),
        },
      })
    },
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- sdLabel and raw follow view and stage
    [view, xs, ys, values.boundary, data, names, t, stage],
  )
  const modelParams = model.namedSteps['model']?.params as { iterations?: number } | undefined
  const stepName = stepIndex < 0 ? null : STEP_NAMES[stepIndex]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A pipeline's fitted state, step by step"
      purpose="A pipeline is fitted step by step: each step learns its state from the data as the previous steps left it, and the last step's prediction is a function of the raw input."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · pipeline" columns={2}>
            <NumberField
              label="polynomial degree"
              value={degree}
              onChange={(v) => set({ degree: v })}
              min={1}
              max={4}
              step={1}
              integer
            />
            <NumberField label="l2" value={l2} onChange={(v) => set({ l2: v })} min={0.001} max={10} step={0.001} log />
          </ControlPanel>
          <ControlPanel title="2 · stage" columns={2}>
            <Select
              label="show the data as this step sees it"
              value={stage}
              options={STAGES}
              onChange={(v) => set({ stage: v })}
            />
            <Toggle
              label="decision boundary (P = 0.5)"
              value={values.boundary}
              onChange={(v) => set({ boundary: v })}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'training accuracy', value: formatValue(scores.accuracy) },
        { label: 'training log loss', value: formatValue(scores.logLoss) },
        { label: 'features', value: names.length },
        { label: 'IRLS steps', value: modelParams?.iterations ?? '—' },
      ]}
      caption="pipeline([standardScaler(), polynomialFeatures(), standardScaler(), linearModel({ family: 'binomial' })]) of omai-engine/learn, fitted once; choose a stage to see the data as that step sees it and the step's fitted state. The raw axes differ by a factor of six in spread, and the first scaler brings them to unit variance. The polynomial features let a linear classifier draw the parabola, but their spreads differ again (at degree 4 the x₀⁴ column dwarfs x₀ on the shared colour scale), so a second scaler standardises each feature before the L2-penalised fit, which would otherwise shrink the features unequally. The final stage is P(y = 1 | x) of the whole pipeline on raw inputs, with its 0.5 contour in ink while the decision boundary is on. Degree 1 cannot separate the classes."
    >
      <div className="grid gap-3 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart aspect={1.3} build={build} />
        <div className="max-h-96 overflow-auto rounded-md border p-2">
          {stepName === null ? (
            <p className="text-xs text-muted-foreground">The raw input has no fitted state.</p>
          ) : (
            <StateTree value={model.namedSteps[stepName]?.params ?? {}} name={stepName} />
          )}
        </div>
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

type MapName = 'log' | 'log1p' | 'box-cox' | 'none'
const MAP_OPTIONS: readonly { value: MapName; label: string }[] = [
  { value: 'log', label: 'log' },
  { value: 'log1p', label: 'log1p' },
  { value: 'box-cox', label: 'box-cox' },
  { value: 'none', label: 'none' },
]
/** The name of the predictive law on y for each map. */
const LAW: Record<MapName, string> = {
  log: 'log-normal',
  log1p: 'log-normal − 1',
  'box-cox': 'inverse Box–Cox of a normal',
  none: 'normal',
}
const XS = grid(-3, 3, 121)
const YS = grid(0.01, 12, 300)
const AT_STEP = 0.05

/**
 * A linear regression fitted to z = g(y), with its Gaussian predictive pushed back through g⁻¹: log gives exp, log1p
 * exp then a shift by −1, Box–Cox (λ by maximum likelihood) the affine map 1 + λz then the power 1/λ; no map leaves
 * the Gaussian on y.
 */
function fitTarget(x: readonly number[], y: readonly number[], map: MapName) {
  const rows = x.map((v) => [v])
  const lambda = map === 'box-cox' ? boxcox(y).lambda : 1
  const g = (v: number) =>
    map === 'log' ? Math.log(v) : map === 'log1p' ? Math.log1p(v) : map === 'box-cox' ? (v ** lambda - 1) / lambda : v
  const inverse =
    map === 'log'
      ? [bijectors.exp()]
      : map === 'log1p'
        ? [bijectors.exp(), bijectors.affine(-1, 1)]
        : map === 'box-cox'
          ? [bijectors.affine(1, lambda), bijectors.power(1 / lambda)]
          : []
  const fitted = linearModel({ alpha: 0 }).fit({ x: rows, y: y.map(g) })
  const predictive = (at: readonly number[]): Distribution => {
    const base = fitted.predictDistribution(at.map((v) => [v]))
    return inverse.length === 0 ? base : transformed(base, inverse)
  }
  return { predictive, lambda }
}

export function TransformedTargetSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 0.4, mapName: 'log' as MapName, at: 1.5 })
  const { sigma, mapName, at } = values
  // log y = 0.3 + 0.7x + σε: a multiplicative, right-skewed target.
  const data = useMemo(() => {
    const x = toFlat(normal(keyFromPath(0, 'lab', 'target', 'x'), [120], { scale: 1.2 }))
    const e = toFlat(normal(keyFromPath(0, 'lab', 'target', 'e'), [120]))
    return { x, y: x.map((v, i) => Math.exp(0.3 + 0.7 * v + sigma * e[i])) }
  }, [sigma])
  const model = useMemo(() => fitTarget(data.x, data.y, mapName), [data, mapName])
  const fit = useMemo(() => {
    const d = model.predictive(XS)
    return {
      lo: toFlat(d.ppf(0.05)),
      hi: toFlat(d.ppf(0.95)),
      decide: toFlat(d.ppf(0.5)),
      expect: toFlat(d.mean()),
      // The mean log density of the training targets under their own predictive.
      score: (() => {
        const lp = toFlat(model.predictive(data.x).logProb(data.y))
        return lp.reduce((a, b) => a + b, 0) / lp.length
      })(),
    }
  }, [model, data])
  const here = useMemo(() => {
    const d = model.predictive([at])
    const lp = toFlat(d.logProb(YS.map((v) => [v])))
    return {
      density: lp.map((v) => (Number.isFinite(v) ? Math.exp(v) : 0)),
      median: toFlat(d.ppf(0.5))[0] ?? Number.NaN,
      mean: toFlat(d.mean())[0] ?? Number.NaN,
    }
  }, [model, at])
  const peak = Math.max(1e-6, ...here.density)
  const densityRange = useHeldRange([0, peak * 1.05], mapName)
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.muted, size: 5 }]),
          band([{ name: '90% predictive band', x: XS, lower: fit.lo, upper: fit.hi, colour: t.tab2, opacity: 0.18 }]),
          lines([
            { name: 'decide(x): median', x: XS, y: fit.decide, colour: t.tab0 },
            { name: 'E[y | x]', x: XS, y: fit.expect, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-3, 3] }, y: { label: 'y', limits: [0, 12] } },
      ),
    [data, fit, t],
  )
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons([
            {
              name: `p(y | x = ${formatValue(at)})`,
              points: [[0, YS[0]], ...YS.map((v, i): [number, number] => [here.density[i], v]), [0, YS[YS.length - 1]]],
              colour: t.tab1,
              opacity: 0.25,
              edges: false,
            },
          ]),
          lines([
            { x: here.density, y: YS, colour: t.tab1, width: 1.5 },
            { name: 'median', x: [0, densityRange[1]], y: [here.median, here.median], colour: t.tab0, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'density', limits: [0, densityRange[1]] },
          y: { label: 'y', limits: [0, 12] },
        },
      ),
    [here, at, densityRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A transformed target's predictive distribution"
      purpose="Fitting a regression to g(y) and pushing its Gaussian predictive back through g⁻¹ gives a skewed predictive: for log y a log-normal, whose median (the inverted point prediction) sits below its mean."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={2}>
            <NumberField
              label="noise σ on log y"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.05}
              max={1}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · model" columns={2}>
            <Select label="target map" value={mapName} options={MAP_OPTIONS} onChange={(v) => set({ mapName: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: `predictive at x = ${formatValue(at)}`, value: LAW[mapName] },
        { label: 'median (decide)', value: formatValue(here.median) },
        { label: 'mean', value: formatValue(here.mean) },
        { label: 'training log score', value: formatValue(-fit.score) },
        ...(mapName === 'box-cox' ? [{ label: 'Box–Cox λ', value: formatValue(model.lambda) }] : []),
      ]}
      caption="A linear model (omai-engine/linear) fitted to g(y), with its Gaussian predictive pushed through g⁻¹ as an omai-engine transformed distribution: log gives a log-normal, other maps a general transformed distribution (Box–Cox with λ by maximum likelihood). The median (the inverted point prediction) is below the mean E[y | x] for a right-skewed law. Drag the vertical line to choose x; the right panel is the predictive density there, on the same y axis, with the median dashed. Without a map the Gaussian predictive puts mass on negative y and the log score is worse."
    >
      <div className="grid grid-cols-[3fr_1.1fr] gap-2">
        <ResponsiveChart
          aspect={1.9}
          build={buildFit}
          overlay={
            <DraggableLine
              axis="x"
              value={at}
              onChange={(v) => set({ at: Number((Math.round(v / AT_STEP) * AT_STEP).toFixed(2)) })}
              min={-3}
              max={3}
              step={AT_STEP}
              label="x"
            />
          }
        />
        <ResponsiveChart aspect={0.7} build={buildDensity} />
      </div>
    </FigureFrame>
  )
}
