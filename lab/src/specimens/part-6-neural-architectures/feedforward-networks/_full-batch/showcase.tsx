/**
 * Showcase: a small MLP trained by full-batch L-BFGS against gradient descent, Adam and SGD from the same initial
 * weights. The page's worker runs `full-batch-run.ts` (composed from omai-engine: `mlp`, `lbfgsAlgorithm` stepped by
 * `iterate`, `sgd` and `adam`); the page draws the fit at any recorded iteration from the checkpointed θ.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, contours, heatmap, histogram, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { mse } from 'omai-engine/losses'
import { equal, greater, item, mean, ravel, reshape, sigmoid, sqrt, tensor, toFlat } from 'omai-engine/tensor'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import {
  COMPARISON_OPTIMISERS,
  DATASETS,
  fullBatchData,
  fullBatchModel,
  type Activation,
  type ComparisonOptimiser,
  type FullBatchData,
  type FullBatchInput,
  type FullBatchRun,
  type OptimiserRun,
} from './full-batch-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

const createWorker = () => new Worker(new URL('./full-batch.worker.ts', import.meta.url), { type: 'module' })

const LABELS: Record<ComparisonOptimiser, string> = {
  lbfgs: 'L-BFGS (full batch)',
  'gradient-descent': 'gradient descent (full batch)',
  adam: 'Adam (minibatch)',
  sgd: 'SGD (minibatch)',
}
/** Fixed colour slots by optimiser, whichever are trained. */
const SLOT: Record<ComparisonOptimiser, number> = { lbfgs: 0, 'gradient-descent': 1, adam: 2, sgd: 3 }
const DATA_OPTIONS = (Object.keys(DATASETS) as FullBatchData[]).map((value) => ({
  value,
  label: DATASETS[value].label,
}))
const ACTIVATIONS: readonly { value: Activation; label: string }[] = [
  { value: 'tanh', label: 'tanh' },
  { value: 'gelu', label: 'GELU' },
  { value: 'relu', label: 'ReLU' },
]

const DEFAULTS = {
  data: 'moons' as FullBatchData,
  width: 8,
  depth: 2,
  activation: 'tanh' as Activation,
  optimiser: 'lbfgs' as ComparisonOptimiser,
  compareAll: true as boolean,
  memory: 10,
  tolerance: 1e-6,
  gdStep: 0.3,
  adamStep: 0.01,
  sgdStep: 0.1,
  batchSize: 32,
  l2: 1e-3,
  iterations: 300,
  seed: 0,
  boundary: true as boolean,
}
/** Presets set the controls; Train runs them. */
const PRESETS: Record<string, { label: string; values: Partial<typeof DEFAULTS> }> = {
  smooth: { label: 'tanh on moons: L-BFGS shines', values: { data: 'moons', activation: 'tanh' } },
  kinks: { label: 'ReLU on moons: kinks hurt the line search', values: { data: 'moons', activation: 'relu' } },
  spirals: {
    label: 'tanh on two spirals (16 × 2)',
    values: { data: 'spirals', activation: 'tanh', width: 16, depth: 2 },
  },
  sine: { label: 'ReLU regression of sin x', values: { data: 'sine', activation: 'relu' } },
}

const GRID = 60

/** Evenly spaced points spanning [lo, hi] padded by 10%. */
function spaced(values: readonly number[], count: number): number[] {
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const pad = 0.1 * (hi - lo || 1)
  return Array.from({ length: count }, (_, i) => lo - pad + ((hi - lo + 2 * pad) * i) / (count - 1))
}

/** A placeholder layer, so an empty panel keeps its axes. */
const blank = (t: Tok): Layer => lines([{ x: [0, 1], y: [1, 1], colour: t.grid, width: 0.5 }])

export function FullBatchShowcase() {
  const t = useTokens()
  const { values, set } = useParams(DEFAULTS)
  const settings: FullBatchInput = {
    data: values.data,
    width: values.width,
    depth: values.depth,
    activation: values.activation,
    optimisers: values.compareAll ? COMPARISON_OPTIMISERS : [values.optimiser],
    iterations: values.iterations,
    memory: values.memory,
    tolerance: values.tolerance,
    gdStep: values.gdStep,
    adamStep: values.adamStep,
    sgdStep: values.sgdStep,
    batchSize: values.batchSize,
    l2: values.l2,
    seed: values.seed,
  }
  const trained = useWorkerRun<FullBatchInput, FullBatchRun>(settings, (s) => s, createWorker)
  const result = trained.shown?.result ?? null
  const shown = result?.input ?? settings
  const data = useMemo(() => fullBatchData(shown.data), [shown.data])
  const isClass = DATASETS[shown.data].task === 'classification'
  const runs = useMemo(() => result?.runs ?? [], [result])

  // The fit is shown for one optimiser: the chosen one, or a pick among those trained.
  const [picked, setPicked] = useState<{ run: FullBatchRun; value: ComparisonOptimiser } | null>(null)
  const fitOptimiser = picked && picked.run === result ? picked.value : values.optimiser
  const fitRun: OptimiserRun | undefined = runs.find((r) => r.optimiser === fitOptimiser) ?? runs[0]
  const shots = useMemo(() => fitRun?.checkpoints ?? [], [fitRun])
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  // The checkpoints open at the last one (the trained fit) for each run and optimiser.
  useEffect(() => {
    pause()
    seek(Math.max(0, shots.length - 1))
  }, [shots, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const at = shot && fitRun ? fitRun.iteration.indexOf(shot.iteration) : -1

  const model = useMemo(
    () => fullBatchModel(isClass ? 2 : 1, shown.width, shown.depth, shown.activation, shown.seed),
    [isClass, shown.width, shown.depth, shown.activation, shown.seed],
  )
  const unravel = useMemo(() => ravel(model.params).unravel, [model])
  const axes = useMemo(() => {
    if (!isClass)
      return {
        gx: spaced(
          data.x.map((r) => r[0] ?? 0),
          200,
        ),
        gy: [] as number[],
      }
    return {
      gx: spaced(
        data.x.map((r) => r[0] ?? 0),
        GRID,
      ),
      gy: spaced(
        data.x.map((r) => r[1] ?? 0),
        GRID,
      ),
    }
  }, [data, isClass])
  const gridPoints = useMemo(
    () => tensor(isClass ? axes.gy.flatMap((y) => axes.gx.map((x) => [x, y])) : axes.gx.map((x) => [x])),
    [axes, isClass],
  )
  const X = useMemo(() => tensor(data.x), [data])
  const Y = useMemo(() => tensor(data.y), [data])
  const fit = useMemo(() => {
    if (!shot || !result) return null
    const q = unravel(shot.theta)
    const out = reshape(model.apply(q, gridPoints), [gridPoints.shape[0] ?? 0])
    const train = reshape(model.apply(q, X), [data.x.length])
    const score = isClass ? item(mean(equal(greater(train, 0), Y))) : item(sqrt(mse(train, Y)))
    if (!isClass) return { curve: toFlat(out), field: null, score }
    const p = toFlat(sigmoid(out))
    return { curve: null, field: axes.gy.map((_, i) => p.slice(i * GRID, (i + 1) * GRID)), score }
  }, [shot, result, unravel, model, gridPoints, X, Y, data, isClass, axes])

  const buildFit = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (isClass) {
        if (fit?.field) {
          layers.push(
            heatmap(fit.field, {
              x: axes.gx,
              y: axes.gy,
              ramp: 'rdbu',
              centre: 0.5,
              range: [0, 1],
              label: 'P(class 1)',
              opacity: 0.7,
            }),
          )
          if (values.boundary)
            layers.push(
              contours(fit.field, { x: axes.gx, y: axes.gy, levels: [0.5], colour: t.fg, width: 1, labels: false }),
            )
        }
        layers.push(
          points(
            [0, 1].map((k) => {
              const own = data.x.filter((_, i) => data.y[i] === k)
              return {
                name: `class ${k}`,
                x: own.map((r) => r[0] ?? 0),
                y: own.map((r) => r[1] ?? 0),
                colour: tab(t, k),
                size: 4,
              }
            }),
          ),
        )
      } else {
        layers.push(points([{ name: 'data', x: data.x.map((r) => r[0] ?? 0), y: data.y, colour: t.muted, size: 4 }]))
        if (fit?.curve) layers.push(lines([{ name: 'fit', x: axes.gx, y: fit.curve, colour: t.fg, width: 2 }]))
      }
      const xr: [number, number] = [axes.gx[0] ?? 0, axes.gx.at(-1) ?? 1]
      return cartesian(layers, {
        figure: fig,
        ...(isClass ? { aspect: 'equal' as const } : {}),
        title: fitRun
          ? `${LABELS[fitRun.optimiser]}, iteration ${shot?.iteration ?? 0}`
          : trained.running
            ? 'training…'
            : 'the fit',
        x: { label: isClass ? 'x₁' : 'x', limits: xr },
        y: {
          label: isClass ? 'x₂' : 'y',
          ...(isClass ? { limits: [axes.gy[0] ?? 0, axes.gy.at(-1) ?? 1] as [number, number] } : {}),
        },
      })
    },
    [fit, isClass, axes, data, values.boundary, fitRun, shot, trained.running, t],
  )

  const curveChart = useCallback(
    (fig: Figure, title: string, xLabel: string, xOf: (r: OptimiserRun) => number[]) =>
      cartesian(
        runs.length > 0
          ? [
              lines(
                runs.map((r) => ({
                  name: LABELS[r.optimiser],
                  x: xOf(r),
                  y: r.loss.map((v) => Math.max(1e-12, v)),
                  colour: tab(t, SLOT[r.optimiser]),
                })),
              ),
            ]
          : [blank(t)],
        {
          figure: fig,
          title: runs.length > 0 ? title : trained.running ? 'training…' : 'press Train',
          x: { label: xLabel },
          y: { label: 'training objective', scale: 'log' },
        },
      ),
    [runs, trained.running, t],
  )
  const buildByIteration = useCallback(
    (fig: Figure) => curveChart(fig, 'objective by iteration', 'iteration', (r) => r.iteration),
    [curveChart],
  )
  const buildByEvaluations = useCallback(
    (fig: Figure) =>
      curveChart(fig, 'objective by gradient evaluations', 'full-data gradient evaluations', (r) => r.evaluations),
    [curveChart],
  )

  const lbfgs = runs.find((r) => r.optimiser === 'lbfgs')
  const lbfgsIters = useMemo(() => (lbfgs ? lbfgs.stepSize.map((_, k) => k + 1) : []), [lbfgs])
  const kept = useMemo(() => {
    const out = { x: [] as number[], y: [] as number[], skipX: [] as number[], skipY: [] as number[] }
    lbfgs?.curvature.forEach((sy, k) => {
      if (lbfgs.skipped[k] || !(sy > 0)) {
        out.skipX.push(k + 1)
        out.skipY.push(Math.max(Math.abs(sy) || 0, 1e-12))
      } else {
        out.x.push(k + 1)
        out.y.push(sy)
      }
    })
    return out
  }, [lbfgs])
  const meanEvals = lbfgs?.lineEvaluations.length
    ? lbfgs.lineEvaluations.reduce((a, b) => a + b, 0) / lbfgs.lineEvaluations.length
    : Number.NaN
  const internal = useCallback(
    (fig: Figure, title: string, label: string, layers: Layer[], log: boolean) =>
      cartesian(lbfgs ? layers : [blank(t)], {
        figure: fig,
        legend: title === 'curvature sᵀy',
        title: lbfgs ? title : 'train with L-BFGS (or compare all)',
        x: { label: 'iteration' },
        y: { label, ...(log ? { scale: 'log' as const } : {}) },
      }),
    [lbfgs, t],
  )
  const buildAlpha = useCallback(
    (fig: Figure) =>
      internal(
        fig,
        'step length α',
        'step length α',
        [points([{ name: 'α', x: lbfgsIters, y: lbfgs?.stepSize ?? [], colour: tab(t, 0), size: 4 }])],
        true,
      ),
    [internal, lbfgsIters, lbfgs, t],
  )
  const buildEvals = useCallback(
    (fig: Figure) =>
      internal(
        fig,
        'evaluations per iteration',
        'evaluations',
        lbfgsIters.length > 0
          ? [
              histogram(lbfgsIters, {
                bins: lbfgsIters.flatMap((k) => [k - 0.4, k + 0.4]),
                weights: lbfgs?.lineEvaluations ?? [],
                name: 'evaluations',
                colour: tab(t, 0),
                opacity: 1,
              }),
            ]
          : [blank(t)],
        false,
      ),
    [internal, lbfgsIters, lbfgs, t],
  )
  const buildGrad = useCallback(
    (fig: Figure) =>
      internal(
        fig,
        'gradient norm',
        '‖∇f‖',
        [lines([{ name: '‖∇f‖', x: lbfgs?.iteration ?? [], y: lbfgs?.gradNorm ?? [], colour: tab(t, 0) }])],
        true,
      ),
    [internal, lbfgs, t],
  )
  const buildCurvature = useCallback(
    (fig: Figure) => {
      const sets = [{ name: 'stored pair', x: kept.x, y: kept.y, colour: tab(t, 0), size: 4 }]
      if (kept.skipX.length > 0)
        sets.push({ name: 'skipped (|sᵀy|)', x: kept.skipX, y: kept.skipY, colour: t.danger, size: 6 })
      return internal(
        fig,
        'curvature sᵀy',
        'sᵀy',
        kept.x.length + kept.skipX.length > 0 ? [points(sets)] : [blank(t)],
        true,
      )
    },
    [internal, kept, t],
  )

  const total = settings.iterations * settings.optimisers.length
  const status = trained.running
    ? `${Math.round(trained.progress * total)} / ${total} iterations`
    : result
      ? `${result.runs.map((r) => r.iteration.at(-1) ?? 0).reduce((a, b) => a + b, 0)} iterations trained`
      : ''
  const [preset, setPreset] = useState('')
  const presetSelect = (
    <Select
      label="preset (sets the controls; then press Train)"
      value={preset}
      onChange={(key) => {
        setPreset(key)
        const p = PRESETS[key]
        if (p) set({ ...DEFAULTS, ...p.values })
      }}
      options={[
        { value: '', label: 'choose…' },
        ...Object.entries(PRESETS).map(([value, p]) => ({ value, label: p.label })),
      ]}
    />
  )
  const lossAt = fitRun && at >= 0 ? fitRun.loss[at] : undefined
  const gradAt = fitRun && at >= 0 ? fitRun.gradNorm[at] : undefined
  const all = values.compareAll

  return (
    <div className="flex w-full flex-col gap-4">
      <FigureFrame
        width="fill"
        height="auto"
        title="The fit"
        purpose="A small MLP fitted by full-batch L-BFGS or a first-order method: the decision regions (or the regression curve) at any recorded iteration of the chosen optimiser."
        playback={playback}
        controls={
          <div className="flex w-full flex-col gap-3">
            {presetSelect}
            <ControlPanel title="1 · data (classification sets, then regression curves)" columns={1}>
              <Select label="data" value={values.data} options={DATA_OPTIONS} onChange={(v) => set({ data: v })} />
            </ControlPanel>
            <ControlPanel title="2 · network" columns={3}>
              <NumberField
                label="hidden units"
                value={values.width}
                onChange={(v) => set({ width: v })}
                min={1}
                max={64}
                step={1}
                integer
                ladder={[4, 8, 16, 32]}
              />
              <NumberField
                label="hidden layers"
                value={values.depth}
                onChange={(v) => set({ depth: v })}
                min={1}
                max={4}
                step={1}
                integer
                ladder={[1, 2, 3]}
              />
              <Select
                label="activation"
                value={values.activation}
                options={ACTIVATIONS}
                onChange={(v) => set({ activation: v })}
              />
            </ControlPanel>
            <ControlPanel title="3 · optimiser" columns={4}>
              <Select
                label="optimiser"
                value={values.optimiser}
                options={COMPARISON_OPTIMISERS.map((value) => ({ value, label: LABELS[value] }))}
                onChange={(v) => set({ optimiser: v })}
              />
              <Toggle
                label="compare all (same initial weights)"
                value={values.compareAll}
                onChange={(v) => set({ compareAll: v })}
              />
              {(all || values.optimiser === 'lbfgs') && (
                <NumberField
                  label="L-BFGS memory m"
                  value={values.memory}
                  onChange={(v) => set({ memory: v })}
                  min={1}
                  max={50}
                  step={1}
                  integer
                  ladder={[3, 5, 10, 20]}
                />
              )}
              <NumberField
                label="tolerance ‖∇‖"
                value={values.tolerance}
                onChange={(v) => set({ tolerance: v })}
                min={1e-12}
                max={1}
                step={1e-12}
                log
                ladder={[1e-4, 1e-6, 1e-8]}
              />
              {(all || values.optimiser === 'gradient-descent') && (
                <NumberField
                  label="gradient-descent η"
                  value={values.gdStep}
                  onChange={(v) => set({ gdStep: v })}
                  min={1e-4}
                  max={10}
                  step={1e-4}
                  log
                  ladder={[0.1, 0.3, 1]}
                />
              )}
              {(all || values.optimiser === 'adam') && (
                <NumberField
                  label="Adam η"
                  value={values.adamStep}
                  onChange={(v) => set({ adamStep: v })}
                  min={1e-5}
                  max={1}
                  step={1e-5}
                  log
                  ladder={[0.003, 0.01, 0.03]}
                />
              )}
              {(all || values.optimiser === 'sgd') && (
                <NumberField
                  label="SGD η"
                  value={values.sgdStep}
                  onChange={(v) => set({ sgdStep: v })}
                  min={1e-4}
                  max={10}
                  step={1e-4}
                  log
                  ladder={[0.03, 0.1, 0.3]}
                />
              )}
              {(all || values.optimiser === 'adam' || values.optimiser === 'sgd') && (
                <NumberField
                  label="minibatch size"
                  value={values.batchSize}
                  onChange={(v) => set({ batchSize: v })}
                  min={1}
                  max={200}
                  step={1}
                  integer
                  ladder={[8, 16, 32, 64]}
                />
              )}
            </ControlPanel>
            <ControlPanel title="4 · objective and run" columns={3}>
              <NumberField
                label="L2 strength λ"
                value={values.l2}
                onChange={(v) => set({ l2: v })}
                min={0}
                max={1}
                step={1e-4}
                ladder={[0, 1e-4, 1e-3, 1e-2]}
              />
              <NumberField
                label="iterations (each)"
                value={values.iterations}
                onChange={(v) => set({ iterations: v })}
                min={1}
                max={5000}
                step={1}
                integer
                ladder={[100, 200, 300, 500]}
              />
              <NumberField
                label="initialisation seed"
                value={values.seed}
                onChange={(v) => set({ seed: v })}
                min={0}
                max={9999}
                step={1}
                integer
              />
            </ControlPanel>
            <ControlPanel title="5 · show" columns={1}>
              <Toggle
                label="decision boundary (P = 0.5)"
                value={values.boundary}
                onChange={(v) => set({ boundary: v })}
              />
            </ControlPanel>
            <TrainBar run={trained} status={status} />
            {runs.length > 1 && (
              <ControlPanel title="6 · view" columns={1}>
                <Select
                  label="fit shown for"
                  value={fitRun?.optimiser ?? 'lbfgs'}
                  onChange={(v) => result && setPicked({ run: result, value: v })}
                  options={runs.map((r) => ({ value: r.optimiser, label: LABELS[r.optimiser] }))}
                />
              </ControlPanel>
            )}
            <Player
              controller={playback}
              stamp={(i) => `iteration ${shots[Math.min(i, shots.length - 1)]?.iteration ?? 0}`}
            />
          </div>
        }
        readouts={[
          { label: 'optimiser', value: fitRun ? LABELS[fitRun.optimiser] : '—' },
          { label: 'iteration', value: shot ? String(shot.iteration) : '—' },
          { label: 'training objective', value: f3(lossAt) },
          {
            label: isClass ? 'training accuracy' : 'training RMSE',
            value: fit ? (isClass ? `${Math.round(100 * fit.score)}%` : f3(fit.score)) : '—',
          },
          { label: 'gradient norm', value: f3(gradAt) },
          { label: 'wall time (steps)', value: fitRun ? `${Math.round(fitRun.ms)} ms` : '—' },
          { label: 'parameters', value: result ? String(result.parameterCount) : '—' },
          { label: 'stopped', value: fitRun?.stop ?? '—' },
        ]}
        caption={`The run in the page's worker, composed from omai-engine: an MLP (${shown.depth} hidden ${shown.depth === 1 ? 'layer' : 'layers'} of ${shown.width} ${shown.activation} units, one output) on ${data.x.length} points, minimising the mean ${isClass ? 'binary cross-entropy of one logit' : 'squared error'} plus (λ/2)‖W‖² over the weight matrices. L-BFGS (lbfgsAlgorithm) and gradient descent evaluate the whole set at every step; Adam and SGD take minibatches of a fresh permutation each epoch. With compare all, every optimiser starts from the same initial weights (seed ${shown.seed}). ${isClass ? 'The field is P(class 1) on a diverging scale, pale at 0.5; with the decision boundary on, the ink line is its 0.5 contour; points keep their class colours.' : 'The ink curve is the network’s prediction over the inputs; grey points are the training data.'} Play or step through the recorded iterations (the player opens at the last); pick another trained optimiser to compare fits.`}
      >
        <div className="mx-auto w-full max-w-2xl">
          <ResponsiveChart aspect={isClass ? 1.1 : 1.6} build={buildFit} />
        </div>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Convergence"
        purpose="The training objective against iterations and against full-data gradient evaluations, one line per optimiser from the same start: an iteration of L-BFGS costs a line search, a minibatch step only its share of the data."
        readouts={runs.map((r) => ({
          label: LABELS[r.optimiser],
          value: `${f3(r.loss.at(-1))} after ${f3(r.evaluations.at(-1))} evals`,
        }))}
        caption="Log scale. The work axis counts full-data gradient evaluations: one per gradient-descent step, the gradient evaluations of each L-BFGS iteration's line search (often 1, more where the search must backtrack or zoom), and b/n per minibatch step of size b on n points. The second plot is the honest comparison: an L-BFGS iteration is worth several cheap steps, and minibatch methods finish their iterations having touched the data only a few dozen times. The minibatch methods' objective is evaluated on the full set at each record, outside their timed steps. Colours are fixed by optimiser."
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1.4} build={buildByIteration} />
          <ResponsiveChart aspect={1.4} build={buildByEvaluations} />
        </div>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Inside L-BFGS"
        purpose="What each L-BFGS iteration did: the step length its strong Wolfe line search accepted, how many loss-and-gradient evaluations that search took, the gradient norm, and the curvature sᵀy of the pair it stored."
        readouts={[
          { label: 'iterations', value: lbfgs ? String(lbfgs.stepSize.length) : '—' },
          { label: 'evaluations per iteration', value: f3(meanEvals) },
          {
            label: 'α = 1 accepted',
            value: lbfgs?.stepSize.length
              ? `${Math.round((100 * lbfgs.stepSize.filter((a) => a === 1).length) / lbfgs.stepSize.length)}%`
              : '—',
          },
          { label: 'skipped pairs', value: lbfgs ? String(lbfgs.skipped.filter(Boolean).length) : '—' },
          { label: 'stopped', value: lbfgs?.stop ?? '—' },
        ]}
        caption={`L-BFGS (memory m = ${shown.memory}) builds its direction from the last m pairs s = θₖ₊₁ − θₖ, y = ∇fₖ₊₁ − ∇fₖ and stores a pair only when sᵀy > 0 (skipped pairs, drawn in red at |sᵀy|, are left out). That test and the More–Thuente line search both compare values and gradients of one deterministic function, which is why L-BFGS needs full batches: with minibatches, y would mix a change of position with a change of sample, its curvature pairs would be noise, and a step judged on one batch would be tested on another. On a small, smooth problem (tanh or GELU) the unit step is accepted almost every time and each iteration costs about one evaluation. A ReLU network is piecewise linear: its gradient jumps where units switch on or off, so the line search needs more trials, sᵀy can come out zero or negative, and the run may stop early. Try the ReLU preset.`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1.6} build={buildAlpha} />
          <ResponsiveChart aspect={1.6} build={buildEvals} />
          <ResponsiveChart aspect={1.6} build={buildGrad} />
          <ResponsiveChart aspect={1.6} build={buildCurvature} />
        </div>
      </FigureFrame>
    </div>
  )
}
