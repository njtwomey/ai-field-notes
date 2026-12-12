/**
 * Estimators and decisions on omai-engine: least squares with a Gaussian predictive (`linearModel`, family gaussian,
 * and its `predictDistribution`), Bayes decisions of a logistic regression under a cost matrix (`bayesDecision`), and
 * the IRLS (Newton) steps of the logistic fit (`irlsAlgorithm` stepped by `iterate`).
 */
import { useCallback, useEffect, useMemo } from 'react'
import { families } from 'omai-engine/dists'
import { designOf, type FittedLinearModel, irlsAlgorithm, linearModel } from 'omai-engine/linear'
import { accuracyScore, bayesDecision, logLoss, meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

/** n inputs x ~ N(0, 1.5²) and standard-normal noise, from fixed key paths. */
function draws(n: number, seed: string): { x: number[]; noise: number[] } {
  return {
    x: Array.from(toFlat(new Generator(keyFromPath(0, seed, 'x')).normal([n], 0, 1.5))),
    noise: Array.from(toFlat(new Generator(keyFromPath(0, seed, 'noise')).normal([n]))),
  }
}
const rowsOf = (x: readonly number[]) => x.map((v) => [v])
/** The grid of the prediction curves: the data's range padded by 5%. */
function gridOf(x: readonly number[]): { grid: number[]; range: Range } {
  const [lo, hi] = extentOf(x) ?? [-1, 1]
  const pad = 0.05 * (hi - lo || 1)
  const range: Range = [lo - pad, hi + pad]
  return { grid: Array.from(toFlat(linspace(range[0], range[1], 200))), range }
}
/** The fitted parameters, as the fitted state shown under a chart. */
const FittedState = ({ value }: { value: unknown }) => (
  <pre className="max-h-48 overflow-auto rounded-md border p-2 text-xs">{JSON.stringify(value, null, 2)}</pre>
)

export function LinearFitSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({ n: 40, noise: 0.6, l2: 0 })
  const { n, noise, l2 } = s
  const data = useMemo(() => {
    const { x, noise: e } = draws(n, 'linear-fit')
    return { x, y: x.map((v, i) => 1 + 0.8 * v + noise * e[i]) }
  }, [n, noise])
  // A ridge penalty l2 on the summed squares is linearModel's alpha (per-sample scaling) times n.
  const model = useMemo(
    () => linearModel({ family: 'gaussian', alpha: l2 / n }).fit({ x: rowsOf(data.x), y: data.y }),
    [data, l2, n],
  )
  const fit = useMemo(() => {
    const { grid, range } = gridOf(data.x)
    const d = model.predictDistribution(rowsOf(grid))
    const mean = Array.from(toFlat(model.predict(rowsOf(grid))))
    const lower = Array.from(toFlat(d.ppf(0.05)))
    const upper = Array.from(toFlat(d.ppf(0.95)))
    const fitted = toFlat(model.predict(rowsOf(data.x)))
    const mse = meanSquaredError(data.y, fitted).estimate.value
    // The log score of the Gaussian predictive: the mean negative log density of the targets.
    const logp = toFlat(model.predictDistribution(rowsOf(data.x)).logProb(data.y))
    const logScore = -logp.reduce((a, b) => a + b, 0) / logp.length
    return { grid, range, mean, lower, upper, mse, logScore }
  }, [model, data])
  const yRange = useHeldRange(
    niceRange(padRange(extentOf([...data.y, ...fit.lower, ...fit.upper]) ?? [0, 1], 0.04)),
    String(n),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training rows', x: data.x, y: data.y, colour: t.muted, size: 6 }]),
          lines([
            { name: '90% predictive interval', x: fit.grid, y: fit.lower, colour: t.tab2, dash: 'dashed' },
            { x: fit.grid, y: fit.upper, colour: t.tab2, dash: 'dashed' },
            { name: 'decide(x)', x: fit.grid, y: fit.mean, colour: t.tab0 },
            { name: 'E[y | x]', x: fit.grid, y: fit.mean, colour: t.tab1, dash: 'dotted' },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: fit.range }, y: { label: 'y', limits: yRange } },
      ),
    [data, fit, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Least squares with a Gaussian predictive"
      purpose="Least squares gives a point prediction and, with the residual spread σ̂, a Gaussian predictive: a band that holds about 90% of new targets when the model is right."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · data" columns={2}>
            <NumberField label="n" value={n} onChange={(v) => set({ n: v })} min={5} max={200} step={1} integer />
            <NumberField
              label="noise sd"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0.05}
              max={2}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="2 · fit">
            <NumberField label="ridge l2" value={l2} onChange={(v) => set({ l2: v })} min={0} max={50} step={0.5} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'w', value: formatValue(model.params.coef[0]) },
        { label: 'b', value: formatValue(model.params.intercept) },
        { label: 'σ̂', value: formatValue(Math.sqrt(model.params.scale)) },
        { label: 'training MSE', value: formatValue(fit.mse) },
        { label: 'training log score', value: formatValue(fit.logScore) },
      ]}
      caption="The truth is y = 1 + 0.8x + noise; omai-engine linearModel (Gaussian family, ridge alpha = l2/n) fits it. decide(x) and E[y | x] coincide for a Gaussian; the dashed lines are the 5% and 95% quantiles of predictDistribution(x). The ridge penalty shrinks w towards 0 and widens σ̂."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={build} />
        <FittedState value={model.params} />
      </div>
    </FigureFrame>
  )
}

export function DecisionRuleSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({ l2: 1, cost: 4 })
  const { l2, cost } = s
  const data = useMemo(() => {
    const { x, noise } = draws(80, 'decision-rule')
    return { x, y: x.map((v, i) => (1.5 * v - 0.5 + noise[i] > 0 ? 1 : 0)) }
  }, [])
  const model: FittedLinearModel = useMemo(
    () =>
      linearModel({ family: 'binomial', alpha: l2 / data.x.length, solver: 'irls' }).fit({
        x: rowsOf(data.x),
        y: data.y,
      }),
    [data, l2],
  )
  const fit = useMemo(() => {
    const costs = [
      [0, 1],
      [cost, 0],
    ]
    const proba = (x: readonly number[]) => toArray(model.predictProba!(rowsOf(x))) as number[][]
    const { grid, range } = gridOf(data.x)
    const onGrid = proba(grid)
    const onData = proba(data.x)
    return {
      grid,
      range,
      p1: onGrid.map((r) => r[1]),
      decide: bayesDecision(onGrid, costs),
      accuracy: accuracyScore(data.y, bayesDecision(onData, costs)).estimate.value,
      logLoss: logLoss(data.y, onData).estimate.value,
    }
  }, [model, data, cost])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training rows', x: data.x, y: data.y, colour: t.muted, size: 6 }]),
          lines([
            { name: 'decide(x)', x: fit.grid, y: fit.decide, colour: t.tab0 },
            { name: 'P(y = 1 | x)', x: fit.grid, y: fit.p1, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: fit.range }, y: { label: 'y, P(y = 1 | x)', limits: [-0.05, 1.05] } },
      ),
    [data, fit, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bayes decisions under a cost matrix"
      purpose="With a cost matrix the Bayes decision is not the most probable class: decide 1 once P(y = 1 | x) exceeds 1/(1 + cost of a miss), so a costly miss moves the switch left."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · fit">
            <NumberField label="l2" value={l2} onChange={(v) => set({ l2: v })} min={0.01} max={20} step={0.01} />
          </ControlPanel>
          <ControlPanel title="2 · decision">
            <NumberField
              label="cost of a false negative"
              value={cost}
              onChange={(v) => set({ cost: v })}
              min={0.1}
              max={10}
              step={0.1}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'decide 1 when P(y = 1 | x) >', value: formatValue(1 / (1 + cost)) },
        { label: 'accuracy', value: formatValue(fit.accuracy) },
        { label: 'log loss', value: formatValue(fit.logLoss) },
        { label: 'Newton steps', value: model.params.iterations },
      ]}
      caption="omai-engine bayesDecision replaces logistic regression's argmax with the decision that minimises expected cost (linearModel, binomial family by IRLS, alpha = l2/n). A false alarm costs 1; as a missed positive costs more, the threshold on P(y = 1 | x) falls to 1/(1 + cost) and decide(x) switches to 1 further left."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={build} />
        <FittedState value={model.params} />
      </div>
    </FigureFrame>
  )
}

export function IrlsTraceSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({ l2: 0.1 })
  const { l2 } = s
  const trace = useMemo(() => {
    const { x, noise } = draws(60, 'irls')
    const y = x.map((v, i) => (2 * v + 0.8 * noise[i] > 0 ? 1 : 0))
    const problem = {
      design: designOf({ x: rowsOf(x), y }, 'IrlsTraceSpecimen'),
      family: families.binomial(),
      link: families.linkByName('logit'),
      alpha: l2 / x.length,
      l1Ratio: 0,
      fitIntercept: true,
    }
    return Array.from(iterate(irlsAlgorithm(problem), { maxSteps: 50, seed: 0 }), (st) => st.state)
  }, [l2])
  const count = trace.length
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(playback.frame, count - 1)
  const steps = useMemo(() => trace.map((_, i) => i), [trace])
  // The start (step 0) has no objective yet: it is drawn from step 1.
  const loss = useMemo(() => trace.map((st) => (Number.isFinite(st.objective) ? st.objective : Number.NaN)), [trace])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'penalised loss', x: steps, y: loss, colour: t.tab0, markers: true }]),
          points([{ name: 'current', x: [k], y: [loss[k]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: [0, Math.max(1, count - 1)] },
          y: { label: 'penalised loss' },
        },
      ),
    [steps, loss, k, count, t],
  )
  const st = trace[k]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Newton's method (IRLS) for logistic regression"
      purpose="Logistic regression is fitted by Newton's method (IRLS): a few steps take the penalised loss to its minimum, fewer the stronger the penalty."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · penalty">
            <NumberField label="l2" value={l2} onChange={(v) => set({ l2: v })} min={0.001} max={5} step={0.001} />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `step ${i}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'step', value: k },
        { label: 'penalised loss', value: formatValue(loss[k]) },
        { label: 'w', value: formatValue(st.coef[0] ?? Number.NaN) },
        { label: 'b', value: formatValue(st.intercept) },
        { label: 'step halvings', value: st.halvings },
      ]}
      caption="omai-engine irlsAlgorithm, stepped by iterate (alpha = l2/n, the per-sample penalised deviance as the loss). The penalised loss falls fast once full Newton steps are taken; a weaker penalty on nearly separable data needs more steps. Play from step 0."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.5} build={build} />
    </FigureFrame>
  )
}
