/**
 * Variational inference on omai-engine: black-box VI with pathwise and score-function ELBO gradients and Adam, and the
 * variance of those gradients (vi-study.ts, run in vi.worker.ts); CAVI on a Bayesian Gaussian mixture with
 * `variationalMixtureAlgorithm` (mixture-study.ts); and CAVI for a Gaussian with unknown mean and precision
 * (cavi-normal-gamma.ts).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, contours, heatmap, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, type Range } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { caviRun, exactPosterior, logEvidence, type Prior, statistics } from './cavi-normal-gamma'
import { caviMixture, mixtureData } from './mixture-study'
import {
  type BbviRun,
  densityGrid,
  type Estimator,
  type Family,
  parametersOf,
  qOf,
  S_GRID,
  STEPS,
  TARGET_NAMES,
  TARGETS,
  type TargetName,
  VARIANCE_ESTIMATORS,
  type VarianceLine,
  type ViJob,
  type ViResult,
} from './vi-study'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(digits))) : '—')
const f3 = (v: number) => fmt(v, 3)
const f4 = (v: number) => fmt(v, 4)

/** The value, once it has stopped changing for `ms`: heavy work runs when a control settles. */
function useSettled<T>(value: T, ms = 250): T {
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

/** A job for vi.worker.ts, started once its input settles; `stale` while a newer input waits or runs. */
function useViJob(input: ViJob, name: string): { result: ViResult | undefined; stale: boolean } {
  const settled = useSettled(input)
  const stages = useMemo(
    () => [
      workerStage<unknown, ViResult>({
        name,
        createWorker: () => new Worker(new URL('./vi.worker.ts', import.meta.url), { type: 'module' }),
        input: (): ViJob => settled,
      }),
    ],
    [settled, name],
  )
  const job = useJob<ViResult>({ stages, inputs: [settled] })
  return { result: job.phase === 'done' ? job.result : undefined, stale: job.phase === 'running' || settled !== input }
}

const option = <T extends string>(value: T) => ({ value, label: value })

// ── Black-box VI ───────────────────────────────────────────────────────────────────────────────────────────────────

const FAMILIES: Family[] = ['mean-field', 'full-rank']
const ESTIMATORS: Estimator[] = ['reparameterisation', 'score']
const BBVI_DEFAULTS = {
  target: 'correlated Gaussian' as TargetName,
  family: 'mean-field' as Family,
  estimator: 'reparameterisation' as Estimator,
  samples: 4,
  lr: 0.05,
}
const START: BbviRun = {
  input: BBVI_DEFAULTS,
  index: [0],
  lambdas: [parametersOf('mean-field', [0, 0])],
  means: [[0, 0]],
  noisy: [Number.NaN],
  accurate: [Number.NaN],
}

export function BlackBoxVi() {
  const tk = useTokens()
  const { values: v, set } = useParams(BBVI_DEFAULTS)
  const { target, family, estimator, samples, lr } = v
  const input = useMemo<ViJob>(
    () => ({ kind: 'bbvi', target, family, estimator, samples, lr }),
    [target, family, estimator, samples, lr],
  )
  const job = useViJob(input, 'black-box VI')
  const run = useLastResult(job.result?.kind === 'bbvi' ? job.result.run : undefined, START)
  const opacity = job.stale ? 0.5 : 1
  const playback = usePlayback(run.index.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const k = Math.min(playback.frame, run.index.length - 1)
  const box = TARGETS[run.input.target].box
  const surface = useMemo(() => densityGrid(TARGETS[run.input.target].logProb, box), [run.input.target, box])
  const qField = useMemo(() => {
    const q = qOf(run.input.family, run.lambdas[k])
    return densityGrid((x) => q.logProb(x), box)
  }, [run, k, box])
  const levels = useMemo(() => {
    const peak = Math.max(...qField.z.flat())
    return [0.1 * peak, 0.5 * peak, 0.9 * peak]
  }, [qField])
  const path = useMemo(() => run.means.slice(0, k + 1), [run, k])
  const mean = run.means[k]
  const elboRange = useHeldRange(
    extentOf([0, ...run.accurate, ...run.noisy].filter(Number.isFinite)) ?? [-1, 0],
    `${run.input.target}/${run.input.family}/${run.input.estimator}`,
  )

  const buildTarget = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(surface.z, { x: surface.x, y: surface.y, ramp: 'blues', colourBar: false, opacity: 0.7, name: 'p' }),
          contours(qField.z, {
            x: qField.x,
            y: qField.y,
            levels,
            labels: false,
            colour: tk.fg,
            width: 1.5,
            opacity,
            name: 'q',
          }),
          lines([
            {
              name: 'mean of q',
              x: path.map((m) => m[0]),
              y: path.map((m) => m[1]),
              colour: tk.tab1,
              width: 2,
              opacity,
            },
          ]),
          points([{ name: 'mean of q now', x: [mean[0]], y: [mean[1]], colour: tk.tab1, size: 9 }]),
        ],
        {
          figure: fig,
          title: `target p and q at step ${run.index[k]}`,
          aspect: 'equal',
          x: { label: 'θ₀', limits: box.x },
          y: { label: 'θ₁', limits: box.y },
        },
      ),
    [surface, qField, levels, path, mean, box, run, k, opacity, tk],
  )
  const buildElbo = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log Z = 0', x: [0, STEPS], y: [0, 0], colour: tk.fg, dash: 'dashed', width: 1 },
            { name: 'ELBO (S draws)', x: run.index, y: run.noisy, colour: tk.tab0, width: 1, opacity: 0.7 * opacity },
            { name: 'ELBO (500 draws)', x: run.index, y: run.accurate, colour: tk.tab1, width: 2, opacity },
          ]),
          points([{ name: 'current', x: [run.index[k]], y: [run.accurate[k]], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'ELBO against step',
          legend: true,
          x: { label: 'step', limits: [0, STEPS] },
          y: { label: 'ELBO', limits: elboRange },
        },
      ),
    [run, k, elboRange, opacity, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Black-box VI fits a Gaussian to a posterior"
      purpose="Adam on stochastic ELBO gradients moves q towards the target; minimising KL(q ‖ p) makes q under-cover: too narrow along correlations with mean field, and on one mode of a mixture."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · target and family" columns={2}>
            <Select
              label="target"
              value={target}
              options={TARGET_NAMES.map(option)}
              onChange={(c) => set({ target: c })}
            />
            <Select label="family" value={family} options={FAMILIES.map(option)} onChange={(c) => set({ family: c })} />
          </ControlPanel>
          <ControlPanel title="2 · gradient estimator and optimiser" columns={3}>
            <Select
              label="estimator"
              value={estimator}
              options={ESTIMATORS.map(option)}
              onChange={(c) => set({ estimator: c })}
            />
            <NumberField
              label="draws per gradient S"
              value={samples}
              onChange={(c) => set({ samples: c })}
              min={2}
              max={50}
              integer
              ladder={[2, 4, 10, 50]}
            />
            <NumberField
              label="Adam learning rate η₀ (η₀/(1 + t/100))"
              value={lr}
              onChange={(c) => set({ lr: c })}
              min={0.005}
              max={0.2}
              step={0.005}
              ladder={[0.01, 0.05, 0.1, 0.2]}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `3 · step ${run.index[i] ?? 0}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'ELBO (500 draws)', value: f3(run.accurate[k]) },
        { label: 'KL(q ‖ p) = −ELBO', value: f3(-run.accurate[k]) },
        { label: 'mean of q', value: mean.map(f3).join(', ') },
      ]}
      caption="Play from the initial q = N(0, I). Left: the target density with contours of q at 10%, 50% and 90% of its peak and the path of q's mean. Right: the ELBO from S fresh draws, as noisy as the optimiser's view, and a 500-draw estimate every 10 steps; the targets are normalised, so the gap to 0 is KL(q ‖ p). With the score estimator and S = 4 the path wanders; the reparameterisation estimator converges with S = 2, the fewest draws omai-engine's estimators take."
    >
      <div className="grid w-full gap-2 md:grid-cols-[1.2fr_1fr]">
        <ResponsiveChart aspect={1.2} build={buildTarget} />
        <ResponsiveChart aspect={1} build={buildElbo} />
      </div>
    </FigureFrame>
  )
}

// ── Gradient variance ──────────────────────────────────────────────────────────────────────────────────────────────

const VARIANCE_DEFAULTS = { target: 'correlated Gaussian' as TargetName, shift: 1 }
const NO_LINES: VarianceLine[] = VARIANCE_ESTIMATORS.map((e) => ({ name: e.name, x: [], y: [] }))

/** Whole decades about the positive values, for a log axis. */
const decades = (values: readonly number[]): Range => {
  const [lo, hi] = extentOf(values.filter((v) => v > 0 && Number.isFinite(v))) ?? [0.1, 10]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

export function GradientVariance() {
  const tk = useTokens()
  const { values: v, set } = useParams(VARIANCE_DEFAULTS)
  const input = useMemo<ViJob>(() => ({ kind: 'variance', target: v.target, shift: v.shift }), [v.target, v.shift])
  const job = useViJob(input, 'gradient variance')
  const curves = useLastResult(job.result?.kind === 'variance' ? job.result.lines : undefined, NO_LINES)
  const opacity = job.stale ? 0.5 : 1
  const yRange = useHeldRange(decades(curves.flatMap((l) => l.y)), v.target)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            curves.map((l, i) => ({
              name: l.name,
              x: l.x,
              y: l.y,
              colour: [tk.tab0, tk.tab1, tk.tab2][i],
              markers: true,
              opacity,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'total variance of the ELBO gradient',
          legend: true,
          x: { label: 'draws per estimate S', scale: 'log', limits: [S_GRID[0], S_GRID[S_GRID.length - 1]] },
          y: { label: 'total variance', scale: 'log', limits: yRange },
        },
      ),
    [curves, yRange, opacity, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The variance of the two ELBO gradient estimators"
      purpose="Both estimators are unbiased, but the reparameterisation gradient uses ∇ log p and has a variance several times below the score function's at every S; a baseline closes part of the gap."
      controls={
        <ControlPanel title="1 · target and q" columns={2}>
          <Select
            label="target"
            value={v.target}
            options={TARGET_NAMES.map(option)}
            onChange={(c) => set({ target: c })}
          />
          <NumberField
            label="offset of q's mean (±s, ∓s)"
            value={v.shift}
            onChange={(c) => set({ shift: c })}
            min={0}
            max={3}
            step={0.1}
          />
        </ControlPanel>
      }
      caption="Total variance Σᵢ Var ĝᵢ of each estimator of the ELBO gradient at a mean-field q = N((s, −s), I), from 100 repeats per point, against the number of draws S (both axes logarithmic); at S = 1 it is the single-draw variance, from 1000 draws. Every line falls like 1/S; the offsets between them are the point. The leave-one-out baseline needs S ≥ 2."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}

// ── CAVI on a Gaussian mixture ─────────────────────────────────────────────────────────────────────────────────────

const XS = Array.from(toFlat(linspace(-7, 9, 321)))
const ALPHAS = ['0.001', '0.1', '1', '10'] as const
const MIXTURE_DEFAULTS = { n: 300, K: 6, alpha0: '0.001' as (typeof ALPHAS)[number] }
const BINS = 50

export function CaviMixture() {
  const tk = useTokens()
  const { values: v, set } = useParams(MIXTURE_DEFAULTS)
  const settled = useSettled(`${v.n}/${v.K}/${v.alpha0}`)
  const [n, K, alpha0] = settled.split('/').map(Number)
  const data = useMemo(() => mixtureData(n), [n])
  // 80 sweeps over n points and K components, on the page's thread (a fraction of a second at n = 1000, K = 10).
  const run = useMemo(() => caviMixture(data, K, alpha0, XS), [data, K, alpha0])
  const playback = usePlayback(run.steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const i = Math.min(playback.frame, run.steps.length - 1)
  const st = run.steps[i]
  const histTop = useMemo(() => {
    const counts = new Array<number>(BINS).fill(0)
    for (const x of data) if (x >= -7 && x <= 9) counts[Math.min(BINS - 1, Math.floor(((x + 7) / 16) * BINS))]++
    return Math.max(...counts) / (data.length * (16 / BINS))
  }, [data])
  const densityRange = useHeldRange([0, Math.max(histTop, ...run.steps.flatMap((s) => s.density)) * 1.05], String(n))
  const used = st.weights.filter((w) => w > 0.01).length
  const elbos = useMemo(() => run.steps.map((s) => s.elbo), [run])
  const iterations = useMemo(() => run.steps.map((_, t) => t), [run])
  const buildDensity = useCallback(
    (fig: Figure) => {
      const tabs = [tk.tab0, tk.tab1, tk.tab2, tk.tab3, tk.tab4, tk.tab5, tk.tab6, tk.tab7, tk.tab8, tk.tab9]
      return cartesian(
        [
          histogram(data, { bins: BINS, range: [-7, 9], density: true, name: 'data', colour: tk.muted, opacity: 0.5 }),
          lines([
            { name: 'predictive density', x: XS, y: st.density, colour: tk.fg, width: 2.5 },
            ...st.weights.flatMap((w, j) =>
              w > 0.005
                ? [{ name: `component ${j} (E[π] = ${f3(w)})`, x: XS, y: st.components[j], colour: tabs[j % 10] }]
                : [],
            ),
          ]),
        ],
        {
          figure: fig,
          title: `data and predictive density at iteration ${i}`,
          x: { label: 'x', limits: [-7, 9] },
          y: { label: 'density', limits: densityRange },
        },
      )
    },
    [data, st, i, densityRange, tk],
  )
  const buildElbo = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'ELBO', x: iterations, y: elbos, colour: tk.tab0, markers: true }]),
          points([{ name: 'current', x: [i], y: [st.elbo], colour: tk.fg, size: 9 }]),
        ],
        { figure: fig, title: 'ELBO', x: { label: 'iteration' }, y: { label: 'ELBO' } },
      ),
    [iterations, elbos, i, st, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="CAVI on a Bayesian Gaussian mixture"
      purpose="Coordinate ascent alternates responsibilities and component posteriors; the ELBO rises at every iteration, and with a small Dirichlet concentration α₀ surplus components empty out."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · data and model" columns={3}>
            <NumberField
              label="data points"
              value={v.n}
              onChange={(c) => set({ n: c })}
              min={30}
              max={1000}
              step={10}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField label="components K" value={v.K} onChange={(c) => set({ K: c })} min={1} max={10} integer />
            <Select
              label="Dirichlet concentration α₀"
              value={v.alpha0}
              options={ALPHAS.map(option)}
              onChange={(c) => set({ alpha0: c })}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(t) => `2 · iteration ${t}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'ELBO', value: f3(st.elbo) },
        { label: 'components with E[π] > 0.01', value: used },
        { label: 'stopped', value: `${run.status} after ${run.steps.length - 1} iterations` },
      ]}
      caption="Data from three Gaussians (means −3, 0.5, 4). Play from the initialisation, which assigns each point to the nearest of K random data points. Top: the data histogram, the predictive density (a mixture of Student t, Bishop eq. 10.81) and each component weighted by E[πₖ], at the player's iteration. Bottom: the ELBO, which never decreases. With α₀ = 0.001 and K = 6, three components carry the data; with α₀ = 10 all six stay in use. The priors on the means and precisions are set from the data, as scikit-learn sets them."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 280} build={buildDensity} />
        <ResponsiveChart aspect={720 / 170} build={buildElbo} />
      </div>
    </FigureFrame>
  )
}

// ── CAVI for the Gaussian with unknown mean and precision ───────────────────────────────────────────────────────────

const PRIOR: Prior = { mu0: 0, lambda0: 1, a0: 1, b0: 1 }
const NG_MAX = 100
let ngDraws: number[] | undefined
/** The first n of 100 draws from N(1.5, 0.8²), so a larger N adds points. */
const ngData = (n: number) => {
  ngDraws ??= Array.from(toFlat(new Generator(keyFromPath(0, 'ng')).normal([NG_MAX])), (z) => 1.5 + 0.8 * z)
  return ngDraws.slice(0, n)
}

export function CaviNormalGamma() {
  const tk = useTokens()
  const { values: v, set } = useParams({ n: 10, tau0: 0.05 })
  const x = useMemo(() => ngData(v.n), [v.n])
  const exact = useMemo(() => {
    const s = statistics(x)
    const post = exactPosterior(s, PRIOR)
    return {
      meanOfMu: post.mu,
      varianceOfMu: post.b / ((post.a - 1) * post.lambda),
      meanOfTau: post.a / post.b,
      logEvidence: logEvidence(s, PRIOR),
    }
  }, [x])
  const steps = useMemo(() => caviRun(x, PRIOR, v.tau0, 30), [x, v.tau0])
  const last = steps[steps.length - 1]
  const path = useMemo(() => steps.flatMap((s, t) => (t === 0 ? [s.at] : [s.half, s.at])), [steps])
  const elbos = useMemo(() => steps.map((s) => s.elbo), [steps])
  const index = useMemo(() => steps.map((_, t) => t), [steps])
  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'CAVI (E[μ], E[τ])',
              x: path.map((p) => p[0]),
              y: path.map((p) => p[1]),
              colour: tk.tab0,
              markers: true,
            },
          ]),
          points([
            {
              name: 'exact posterior means',
              x: [exact.meanOfMu],
              y: [exact.meanOfTau],
              colour: tk.fg,
              size: 11,
              symbol: 'diamond',
            },
          ]),
        ],
        { figure: fig, title: 'the CAVI path', legend: true, x: { label: 'E[μ]' }, y: { label: 'E[τ]' } },
      ),
    [path, exact, tk],
  )
  const buildElbo = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'ELBO', x: index, y: elbos, colour: tk.tab0, markers: true },
            {
              name: 'log p(x)',
              x: [0, index[index.length - 1]],
              y: [exact.logEvidence, exact.logEvidence],
              colour: tk.fg,
              dash: 'dashed',
              width: 1,
            },
          ]),
        ],
        { figure: fig, title: 'ELBO and log evidence', legend: true, x: { label: 'step' }, y: { label: 'ELBO' } },
      ),
    [index, elbos, exact, tk],
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="CAVI for a Gaussian with unknown mean and precision"
        purpose="The mean-field updates of q(μ) and q(τ) alternate along the axes of (E[μ], E[τ]) and settle on the exact posterior means."
        controls={
          <div className="flex w-full flex-col gap-2">
            <ControlPanel title="1 · data" columns={1}>
              <NumberField
                label="data points N"
                value={v.n}
                onChange={(c) => set({ n: c })}
                min={2}
                max={NG_MAX}
                integer
                ladder={[2, 10, 100]}
              />
            </ControlPanel>
            <ControlPanel title="2 · start" columns={1}>
              <NumberField
                label="starting E[τ]"
                value={v.tau0}
                onChange={(c) => set({ tau0: c })}
                min={0.01}
                max={5}
                step={0.01}
                ladder={[0.05, 0.5, 5]}
              />
            </ControlPanel>
          </div>
        }
        readouts={[
          { label: 'E_q[μ] / exact', value: `${f3(last.q.mu)} / ${f3(exact.meanOfMu)}` },
          { label: 'Var_q[μ] / exact', value: `${f3(1 / last.q.lambda)} / ${f3(exact.varianceOfMu)}` },
          { label: 'E_q[τ] / exact', value: `${f3(last.q.a / last.q.b)} / ${f3(exact.meanOfTau)}` },
        ]}
        caption="Data: N draws from N(1.5, 0.8²); prior μ₀ = 0, λ₀ = 1, a₀ = b₀ = 1. The first update sets E[μ] (horizontal move), the second E[τ] (vertical move). The factorised q matches E[μ] exactly and under-states Var[μ], most visibly for small N."
      >
        <ResponsiveChart aspect={720 / 320} build={buildPath} />
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Its ELBO rises to log p(x)"
        purpose="The ELBO climbs to just below log p(x); the gap is KL(q ‖ p(μ, τ | x)), which stays positive because the posterior does not factorise."
        readouts={[
          { label: 'final ELBO', value: f4(last.elbo) },
          { label: 'log p(x)', value: f4(exact.logEvidence) },
          { label: 'KL(q ‖ p) = log p(x) − ELBO', value: f4(exact.logEvidence - last.elbo) },
        ]}
      >
        <ResponsiveChart aspect={720 / 240} build={buildElbo} />
      </FigureFrame>
    </>
  )
}
