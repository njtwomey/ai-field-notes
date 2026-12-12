/**
 * Off-policy evaluation: logged contextual-bandit feedback from a simulator with known truth (`bandit.ts`, composed
 * from omai-engine's random keys), evaluated by IPS, clipped IPS, SNIPS, the direct method and doubly robust from
 * omai-engine/rl. Logs are redrawn from seeded keys, so the spread of each estimator across logs is its sampling
 * distribution. The page computes summaries of estimates only.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, histogram, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import {
  clippedIps,
  directMethod,
  doublyRobust,
  importanceWeights,
  ips,
  snips,
  type LoggedBandit,
} from 'omai-engine/rl'
import { importanceEss } from 'omai-engine/sampling'
import type { Estimate } from 'omai-engine/base'
import { banditProblem, logBandit, policiesOf, switchDoublyRobust, type BanditProblem } from './bandit'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const ESTIMATORS = ['IPS', 'clipped IPS', 'SNIPS', 'DM', 'DR'] as const
type Name = (typeof ESTIMATORS)[number]

/** Every estimator on one log; the reward model and target come from the problem. */
function estimateAll(log: LoggedBandit<number>, p: BanditProblem, clip: number): Record<Name, Estimate> {
  const { target, model } = policiesOf(p)
  return {
    IPS: ips(log, target),
    'clipped IPS': clippedIps(log, target, { maxWeight: clip }),
    SNIPS: snips(log, target),
    DM: directMethod(log, target, model),
    DR: doublyRobust(log, target, model),
  }
}

const meanOf = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)
const sdOf = (v: readonly number[]) => {
  if (v.length < 2) return 0
  const m = meanOf(v)
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1))
}

/** The value once it has stopped changing for `ms` (a heavy sweep recomputes on release, not on every step). */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** A dashed horizontal or vertical reference line with a label at its end. */
function reference(t: Tok, at: number, axis: 'x' | 'y', span: readonly [number, number], text: string): Layer[] {
  const [a, b] = span
  return [
    lines([
      {
        x: axis === 'y' ? [a, b] : [at, at],
        y: axis === 'y' ? [at, at] : [a, b],
        colour: t.fg,
        dash: 'dashed',
        width: 1.5,
      },
    ]),
    points([
      {
        x: [axis === 'y' ? b : at],
        y: [axis === 'y' ? at : b],
        symbol: 'none',
        labels: [text],
        labelPosition: axis === 'y' ? 'left' : 'right',
        labelOffset: axis === 'y' ? [0, -10] : [0, 10],
      },
    ]),
  ]
}

// ── 1 · Bias and variance as the logging policy sharpens ─────────────────────────────────────────────────────────────

const SHARPNESS = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6]

export function OffPolicySweepSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ n: 400, logs: 60, modelError: 0.6, modelBias: 0.5, seed: 0, clip: 5 })
  const inputs = useMemo(() => ({ ...values }), [values])
  const settled = useSettled(inputs)
  const stale = settled !== inputs
  const sweep = useMemo(() => {
    const { n, logs, modelError, modelBias, seed, clip } = settled
    const out = Object.fromEntries(
      ESTIMATORS.map((e) => [e, { mean: [] as number[], sd: [] as number[], rmse: [] as number[] }]),
    ) as Record<Name, { mean: number[]; sd: number[]; rmse: number[] }>
    const truth: number[] = []
    for (const beta of SHARPNESS) {
      const p = banditProblem(keyFromPath(seed, 'lab', 'ope', 'problem'), {
        n,
        loggingSharpness: beta,
        exploration: 0.02,
        modelError,
        modelBias,
      })
      truth.push(p.trueValue)
      const draws = Object.fromEntries(ESTIMATORS.map((e) => [e, [] as number[]])) as Record<Name, number[]>
      for (let r = 0; r < logs; r++) {
        const est = estimateAll(logBandit(keyFromPath(seed, 'lab', 'ope', 'logs', r), p), p, clip)
        for (const e of ESTIMATORS) draws[e].push(est[e].value)
      }
      for (const e of ESTIMATORS) {
        const m = meanOf(draws[e])
        const sd = sdOf(draws[e])
        out[e].mean.push(m)
        out[e].sd.push(sd)
        out[e].rmse.push(Math.sqrt((m - p.trueValue) ** 2 + sd * sd))
      }
    }
    return { truth, out }
  }, [settled])
  const { truth, out } = sweep
  const fade = stale ? 0.45 : 1
  const buildValue = useCallback(
    (fig: Figure) => {
      const top = Math.max(...ESTIMATORS.flatMap((e) => out[e].mean.map((m, i) => m + out[e].sd[i])), ...truth)
      const low = Math.min(...ESTIMATORS.flatMap((e) => out[e].mean.map((m, i) => m - out[e].sd[i])), ...truth)
      return cartesian(
        [
          band(
            ESTIMATORS.map((e, k) => ({
              x: SHARPNESS,
              lower: out[e].mean.map((m, i) => m - out[e].sd[i]),
              upper: out[e].mean.map((m, i) => m + out[e].sd[i]),
              colour: tab(t, k),
              opacity: 0.12 * fade,
            })),
          ),
          lines([
            ...ESTIMATORS.map((e, k) => ({ name: e, x: SHARPNESS, y: out[e].mean, colour: tab(t, k), opacity: fade })),
            { name: 'true V(π)', x: SHARPNESS, y: truth, colour: t.fg, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'logging sharpness β₀ (0 = uniform)', limits: [0, 6] },
          y: { label: 'estimate of V(π)', limits: [low, top] },
        },
      )
    },
    [out, truth, t, fade],
  )
  const buildRmse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            ESTIMATORS.map((e, k) => ({
              name: e,
              x: SHARPNESS,
              y: out[e].rmse,
              colour: tab(t, k),
              markers: true,
              opacity: fade,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'logging sharpness β₀ (0 = uniform)', limits: [0, 6] },
          y: { label: 'RMSE', limits: [0, Math.max(1e-9, ...ESTIMATORS.flatMap((e) => out[e].rmse))] },
        },
      ),
    [out, t, fade],
  )
  const last = SHARPNESS.length - 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Extreme propensities make IPS noisy; a model makes it biased"
      purpose="IPS is unbiased for any logging policy that covers the target's actions, but its variance grows with the importance weights; the direct method has little variance and the model's bias; doubly robust keeps IPS's unbiasedness at much lower variance."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · logs" columns={3}>
            <NumberField
              label="rounds per log n"
              value={values.n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={20000}
              step={1}
              integer
              ladder={[100, 400, 2000]}
            />
            <NumberField
              label="logs drawn"
              value={values.logs}
              onChange={(v) => set({ logs: v })}
              min={5}
              max={1000}
              step={1}
              integer
              ladder={[30, 60, 200]}
            />
            <NumberField
              label="reward model error"
              value={values.modelError}
              onChange={(v) => set({ modelError: v })}
              min={0}
              max={2}
              step={0.05}
            />
            <NumberField
              label="reward model bias (logit shift)"
              value={values.modelBias}
              onChange={(v) => set({ modelBias: v })}
              min={-1.5}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · estimators" columns={3}>
            <NumberField
              label="clip M"
              value={values.clip}
              onChange={(v) => set({ clip: v })}
              min={0.01}
              max={1000}
              step={0.01}
              log
              ladder={[2, 5, 20, 100]}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: `true V(π) at β₀ = ${SHARPNESS[last]}`, value: fmt(truth[last]) },
        ...ESTIMATORS.map((e) => ({
          label: `${e} mean ± sd`,
          value: `${fmt(out[e].mean[last])} ± ${fmt(Math.abs(out[e].sd[last]) < 1e-12 ? 0 : out[e].sd[last], 2)}`,
        })),
      ]}
      caption="Each estimator (omai-engine/rl) is run on the given number of logs drawn from the same contexts; the band is its mean ± one standard deviation across logs, the ink curve the target's true value. As the logging policy β₀ sharpens, the actions the target prefers become rare in the logs, their importance weights grow, and IPS spreads. Clipping at M cuts the spread but pulls the estimate down; SNIPS is stable but slightly biased; the direct method is as wrong as its reward model (change the model bias); doubly robust stays centred on the truth. Recomputed when the controls settle."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 300} build={buildValue} />
        <ResponsiveChart aspect={720 / 200} build={buildRmse} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · The clipping trade-off ───────────────────────────────────────────────────────────────────────────────────────

type Method = 'clip' | 'switch'
const METHODS: readonly { value: Method; label: string }[] = [
  { value: 'clip', label: 'clipped IPS: weights capped at M' },
  { value: 'switch', label: 'switch-DR: the model above τ' },
]
const CAPS = Array.from({ length: 25 }, (_, i) => 10 ** (-0.5 + (3.5 * i) / 24))
const CAP_RANGE: [number, number] = [CAPS[0], CAPS[CAPS.length - 1]]

/** A log axis range that only grows while its key is unchanged. */
function useHeldLog(lo: number, hi: number, key: string): readonly [number, number] {
  const [held, setHeld] = useState({ key, lo, hi })
  const next = held.key === key ? { key, lo: Math.min(held.lo, lo), hi: Math.max(held.hi, hi) } : { key, lo, hi }
  if (next.key !== held.key || next.lo !== held.lo || next.hi !== held.hi) setHeld(next)
  return [next.lo, next.hi]
}

export function ClippingSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    sharpness: 4,
    n: 400,
    logs: 60,
    seed: 0,
    method: 'clip' as Method,
    modelError: 0.6,
    modelBias: 0.5,
  })
  const inputs = useMemo(() => ({ ...values }), [values])
  const settled = useSettled(inputs)
  const stale = settled !== inputs
  const sweep = useMemo(() => {
    const { sharpness, n, logs, seed, method, modelError, modelBias } = settled
    const p = banditProblem(keyFromPath(seed, 'lab', 'ope', 'problem'), {
      n,
      loggingSharpness: sharpness,
      exploration: 0.02,
      modelError,
      modelBias,
    })
    const { target, model } = policiesOf(p)
    const draws = Array.from({ length: logs }, (_, r) => logBandit(keyFromPath(seed, 'lab', 'ope', 'logs', r), p))
    const bias2: number[] = []
    const variance: number[] = []
    const mse: number[] = []
    for (const M of CAPS) {
      const v = draws.map((L) =>
        method === 'clip' ? clippedIps(L, target, { maxWeight: M }).value : switchDoublyRobust(L, target, model, M),
      )
      const m = meanOf(v)
      const s = sdOf(v)
      bias2.push((m - p.trueValue) ** 2)
      variance.push(s * s)
      mse.push((m - p.trueValue) ** 2 + s * s)
    }
    const plain = draws.map((L) => (method === 'clip' ? ips(L, target) : doublyRobust(L, target, model)).value)
    const plainMse = (meanOf(plain) - p.trueValue) ** 2 + sdOf(plain) ** 2
    const maxWeight = Math.max(...draws.flatMap((L) => importanceWeights(L, target)))
    return { method, bias2, variance, mse, plainMse, maxWeight }
  }, [settled])
  const { bias2, variance, mse, plainMse, maxWeight } = sweep
  const best = mse.indexOf(Math.min(...mse))
  const positive = [...bias2, ...variance, ...mse, plainMse].filter((v) => v > 0)
  const errRange = useHeldLog(
    Math.min(...positive) / 1.5,
    Math.max(...positive) * 1.5,
    `${values.method}/${values.sharpness}/${values.n}`,
  )
  const plainName = sweep.method === 'clip' ? 'IPS (M = ∞)' : 'DR (τ = ∞)'
  const fade = stale ? 0.45 : 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'bias²', x: CAPS, y: bias2.map((v) => (v > 0 ? v : Number.NaN)), colour: t.tab0, opacity: fade },
            {
              name: 'variance',
              x: CAPS,
              y: variance.map((v) => (v > 0 ? v : Number.NaN)),
              colour: t.tab1,
              opacity: fade,
            },
            {
              name: 'MSE',
              x: CAPS,
              y: mse.map((v) => (v > 0 ? v : Number.NaN)),
              colour: t.fg,
              markers: true,
              opacity: fade,
            },
          ]),
          ...reference(t, plainMse, 'y', CAP_RANGE, plainName),
          points([{ name: 'least MSE', x: [CAPS[best]], y: [mse[best]], colour: t.tab2, size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: values.method === 'clip' ? 'clip M' : 'threshold τ', scale: 'log', limits: CAP_RANGE },
          y: { label: 'squared error', scale: 'log', limits: errRange },
        },
      ),
    [bias2, variance, mse, plainMse, best, plainName, errRange, values.method, t, fade],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Clipping trades variance for bias"
      purpose="Capping the importance weights at M removes the variance of the rare, heavily weighted rounds and adds a bias that grows as M falls; the mean squared error is least in between."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · logs" columns={4}>
            <NumberField
              label="logging sharpness β₀"
              value={values.sharpness}
              onChange={(v) => set({ sharpness: v })}
              min={0}
              max={6}
              step={0.1}
            />
            <NumberField
              label="rounds per log n"
              value={values.n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={20000}
              step={1}
              integer
              ladder={[100, 400, 2000]}
            />
            <NumberField
              label="logs drawn"
              value={values.logs}
              onChange={(v) => set({ logs: v })}
              min={5}
              max={1000}
              step={1}
              integer
              ladder={[30, 60, 200]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · estimator" columns={3}>
            <Select label="estimator" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
            {values.method === 'switch' && (
              <NumberField
                label="reward model error"
                value={values.modelError}
                onChange={(v) => set({ modelError: v })}
                min={0}
                max={2}
                step={0.05}
              />
            )}
            {values.method === 'switch' && (
              <NumberField
                label="reward model bias (logit shift)"
                value={values.modelBias}
                onChange={(v) => set({ modelBias: v })}
                min={-1.5}
                max={1.5}
                step={0.05}
              />
            )}
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'best M', value: fmt(CAPS[best]) },
        { label: 'MSE at best M', value: fmt(mse[best]) },
        { label: `MSE of ${plainName}`, value: fmt(plainMse) },
        { label: 'largest weight seen', value: fmt(maxWeight) },
      ]}
      caption="Squared bias, variance and their sum, the mean squared error, of the estimate over the drawn logs, for each cap (log axes). Above the largest weight nothing is clipped and the curves meet the unclipped estimator's error (dashed). With switch-DR (composed from omai-engine's doublyRobust and directMethod), rounds whose weight exceeds τ fall back on the reward model, so its bias is the model's error on those actions: lower the model error to see the best τ fall. Recomputed when the controls settle."
    >
      <ResponsiveChart aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}

// ── 3 · One log ──────────────────────────────────────────────────────────────────────────────────────────────────────

/** A count axis that only grows while its key is unchanged. */
function useHeldTop(top: number, key: string): number {
  const [held, setHeld] = useState({ key, top })
  const next = held.key === key ? Math.max(held.top, top) : top
  if (held.key !== key || next !== held.top) setHeld({ key, top: next })
  return next
}

export function OneLogSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ sharpness: 3, n: 1000, modelError: 0.6, modelBias: 0.5, seed: 0 })
  const { sharpness, n, modelError, modelBias, seed } = values
  const problem = useMemo(
    () =>
      banditProblem(keyFromPath(0, 'lab', 'ope', 'one', 'problem'), {
        n,
        loggingSharpness: sharpness,
        exploration: 0.02,
        modelError,
        modelBias,
      }),
    [n, sharpness, modelError, modelBias],
  )
  const { est, weights } = useMemo(() => {
    const log = logBandit(keyFromPath(0, 'lab', 'ope', 'one', 'logs', seed), problem)
    return { est: estimateAll(log, problem, 5), weights: importanceWeights(log, policiesOf(problem).target) }
  }, [problem, seed])
  const logW = useMemo(() => weights.map((w) => Math.log10(Math.max(w, 1e-3))), [weights])
  const ess = useMemo(() => importanceEss(weights.map((w) => Math.log(w))), [weights])
  const counts = useMemo(() => {
    const c = new Array<number>(40).fill(0)
    for (const v of logW) c[Math.min(39, Math.max(0, Math.floor(((v + 3) / 5.5) * 40)))] += 1
    return Math.max(...c)
  }, [logW])
  const top = useHeldTop(counts * 1.1, String(n))
  const intervals = ESTIMATORS.map((e) => est[e].interval ?? [est[e].value, est[e].value])
  const vLow = Math.min(problem.trueValue, ...intervals.map((i) => i[0]))
  const vHigh = Math.max(problem.trueValue, ...intervals.map((i) => i[1]))
  const pad = 0.05 * (vHigh - vLow || 1)
  const vRange = useHeldTop(vHigh + pad, `${n}/${sharpness}/${modelError}/hi`)
  const vBottom = -useHeldTop(-(vLow - pad), `${n}/${sharpness}/${modelError}/lo`)
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(logW, { bins: 40, range: [-3, 2.5], name: 'weights', colour: t.tab0, opacity: 0.8 }),
          ...reference(t, 0, 'x', [0, top], 'w = 1'),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'log₁₀ importance weight', limits: [-3, 2.5] },
          y: { label: 'rounds', limits: [0, top] },
        },
      ),
    [logW, top, t],
  )
  const buildEstimates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '95% interval',
              x: ESTIMATORS.flatMap((_, k) => [k, k, Number.NaN]),
              y: intervals.flatMap(([lo, hi]) => [lo, hi, Number.NaN]),
              colour: t.tab0,
              width: 3,
            },
          ]),
          points([
            {
              name: 'estimate',
              x: ESTIMATORS.map((_, k) => k),
              y: ESTIMATORS.map((e) => est[e].value),
              colour: t.fg,
              size: 9,
            },
          ]),
          ...reference(t, problem.trueValue, 'y', [-0.5, ESTIMATORS.length - 0.5], 'true V(π)'),
        ],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'estimator',
            limits: [-0.5, ESTIMATORS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ESTIMATORS[v] ?? '') : ''),
          },
          y: { label: 'V̂(π) with 95% interval', limits: [vBottom, vRange] },
        },
      ),
    [est, intervals, problem, vBottom, vRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One log: its importance weights and five estimates"
      purpose="A log's importance weights π/π₀ show how much of it the target policy can use: a heavy right tail and a small effective sample size mean a few rounds decide the IPS estimate."
      controls={
        <ControlPanel title="1 · log" columns={3}>
          <NumberField
            label="logging sharpness β₀"
            value={sharpness}
            onChange={(v) => set({ sharpness: v })}
            min={0}
            max={6}
            step={0.1}
          />
          <NumberField
            label="rounds n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={50000}
            step={1}
            integer
            ladder={[200, 1000, 5000]}
          />
          <NumberField
            label="reward model error"
            value={modelError}
            onChange={(v) => set({ modelError: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <NumberField
            label="reward model bias (logit shift)"
            value={modelBias}
            onChange={(v) => set({ modelBias: v })}
            min={-1.5}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="log seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={50}
            step={1}
            integer
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'true V(π)', value: fmt(problem.trueValue) },
        { label: "logging policy's value", value: fmt(problem.loggingValue) },
        { label: 'effective sample size', value: `${fmt(ess)} of ${n}` },
        { label: 'largest weight', value: fmt(Math.max(...weights)) },
      ]}
      caption="Left: the importance weights of the logged actions (log scale; weights below 10⁻³ are drawn at −3). Right: each estimator's value on this log with its 95% normal interval, against the true value (dashed). The effective sample size is Kish's (Σw)²/Σw² (omai-engine importanceEss). Change the log seed to see a fresh log from the same policies: the IPS interval is wide and moves the most."
    >
      <div className="grid grid-cols-2 gap-2">
        <ResponsiveChart aspect={1.3} build={buildWeights} />
        <ResponsiveChart aspect={1.3} build={buildEstimates} />
      </div>
    </FigureFrame>
  )
}
