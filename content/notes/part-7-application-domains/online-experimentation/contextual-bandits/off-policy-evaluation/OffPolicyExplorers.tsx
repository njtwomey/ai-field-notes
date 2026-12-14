import { useCallback, useMemo, useState } from 'react'
import { effectiveSampleSize } from 'omai-engine/causal'
import { keyFromPath } from 'omai-engine/random'
import {
  clippedIps,
  directMethod,
  doublyRobust,
  importanceWeights,
  ips,
  snips,
  type LoggedBandit,
  type RewardModel,
  type TargetPolicy,
} from 'omai-engine/rl'
import { histogram as binCounts } from 'omai-engine/stats'
import { item, mean, std, toFlat } from 'omai-engine/tensor'
import type { Estimate } from 'omai-engine/base'
import { cartesian, histogram, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { banditProblem, logBandit, switchDoublyRobust, type BanditProblem } from '../_shared/bandit-problem'
import { decadeRange } from '../../_shared/held'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const ESTIMATORS = ['IPS', 'clipped IPS', 'SNIPS', 'DM', 'DR'] as const
type Name = (typeof ESTIMATORS)[number]

/** A problem's policies as plain functions of the round index i, the context omai's estimators pass back. */
type Policies = { target: TargetPolicy<number>; model: RewardModel<number> }

function policiesOf(p: BanditProblem): Policies {
  return { target: (i) => p.target[i], model: (i, a) => p.rewardModel[i][a] }
}

/** An estimate with its 95% normal-approximation interval. */
type Interval = { value: number; lower: number; upper: number }
const withInterval = (e: Estimate): Interval => ({
  value: e.value,
  lower: e.interval?.[0] ?? NaN,
  upper: e.interval?.[1] ?? NaN,
})

function estimateAll(log: LoggedBandit<number>, p: Policies, clip: number): Record<Name, Interval> {
  return {
    IPS: withInterval(ips(log, p.target)),
    'clipped IPS': withInterval(clippedIps(log, p.target, { maxWeight: clip })),
    SNIPS: withInterval(snips(log, p.target)),
    DM: withInterval(directMethod(log, p.target, p.model)),
    DR: withInterval(doublyRobust(log, p.target, p.model)),
  }
}

const meanOf = (v: number[]) => item(mean(v))
const sdOf = (v: number[]) => (v.length > 1 ? item(std(v, undefined, { ddof: 1 })) : 0)

// ── 1 · One log: importance weights & 5 estimators ───────────────────────────────────────────────────────────────

export function OneLogExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ sharpness: 3, n: 1000, modelError: 0.6, modelBias: 0.5, seed: 0 })
  const { sharpness, n, modelError, modelBias, seed } = values

  const { p, est, weights, ess } = useMemo(() => {
    const prob = banditProblem(keyFromPath(0, 'ope', 'one', 'problem'), {
      n,
      loggingSharpness: sharpness,
      exploration: 0.02,
      modelError,
      modelBias,
    })
    const log = logBandit(keyFromPath(0, 'ope', 'one', 'logs', seed), prob)
    const policies = policiesOf(prob)
    const w = importanceWeights(log, policies.target)
    return { p: prob, est: estimateAll(log, policies, 5), weights: w, ess: effectiveSampleSize(w) }
  }, [n, sharpness, modelError, modelBias, seed])

  const logW = useMemo(() => weights.map((w) => Math.log10(Math.max(w, 1e-3))), [weights])
  const countTop = Math.max(1, ...toFlat(binCounts(logW, { bins: 35, range: [-3, 2.5] }).counts))
  const countRange = useHeldRange([0, countTop * 1.05], String(n))
  const vRange = useHeldRange(
    fitRange([p.trueValue, ...ESTIMATORS.flatMap((e) => [est[e].lower, est[e].upper, est[e].value])], [0, 1], 0.04),
    `${n}/${sharpness}/${modelError}`,
  )

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(logW, { name: 'weights', bins: 35, range: [-3, 2.5], colour: tk.tab0, opacity: 0.45 }),
          referenceLines({ x: [{ value: 0, label: '$w = 1$' }] }, { colour: tk.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ importance weight $\\pi(a \\mid x) / \\pi_0(a \\mid x)$', limits: [-3, 2.5] },
          y: { label: 'rounds', limits: countRange },
        },
      ),
    [logW, countRange, tk],
  )
  const buildEstimates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '95% interval',
              x: ESTIMATORS.flatMap((_, k) => [k, k, NaN]),
              y: ESTIMATORS.flatMap((e) => [est[e].lower, est[e].upper, NaN]),
              colour: tk.tab0,
              width: 3,
            },
          ]),
          points([
            {
              name: 'estimate',
              x: ESTIMATORS.map((_, k) => k),
              y: ESTIMATORS.map((e) => est[e].value),
              colour: tk.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
          referenceLines(
            { y: [{ value: p.trueValue, label: 'true $V(\\pi)$' }] },
            { colour: tk.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          x: {
            label: 'estimator',
            limits: [-0.5, ESTIMATORS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ESTIMATORS[v] ?? '') : ''),
          },
          y: { label: '$\\hat{V}(\\pi)$ with 95% interval', limits: vRange },
        },
      ),
    [est, p.trueValue, vRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One log: importance weights and five estimators"
      purpose="A log's importance weights π/π₀ show how well the logging policy explores the target policy's preferred actions. A heavy right tail and low effective sample size warn that a few rare actions dominate the IPS estimate."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Logging policy & data" columns={3} collapsible={false}>
            <NumberField
              label="Logging sharpness $\beta_0$"
              value={sharpness}
              onChange={(v) => set({ sharpness: v })}
              min={0}
              max={6}
              step={0.5}
              ladder={[0, 1.5, 3, 5]}
            />
            <NumberField
              label="Logged rounds $n$"
              value={n}
              onChange={(v) => set({ n: v })}
              min={200}
              max={5000}
              step={200}
              integer
              ladder={[200, 500, 1000, 2000]}
            />
            <NumberField
              label="Log draw seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
              ladder={[0, 1, 2, 3]}
            />
          </ControlPanel>
          <ControlPanel title="Reward model quality" columns={3} collapsible={false}>
            <NumberField
              label="Model noise error"
              value={modelError}
              onChange={(v) => set({ modelError: v })}
              min={0}
              max={2}
              step={0.2}
              ladder={[0, 0.4, 0.6, 1.2]}
            />
            <NumberField
              label="Model bias (logit shift)"
              value={modelBias}
              onChange={(v) => set({ modelBias: v })}
              min={-1.5}
              max={1.5}
              step={0.25}
              ladder={[-0.5, 0, 0.5, 1.0]}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'True target value $V(\\pi)$', value: fmt(p.trueValue) },
        { label: 'Logging policy value $V(\\pi_0)$', value: fmt(p.loggingValue) },
        { label: 'Effective sample size', value: `${fmt(ess)} / ${n}` },
        { label: 'Maximum weight seen', value: fmt(Math.max(...weights)) },
      ]}
      caption="Left: distribution of logged importance weights on a $\log_{10}$ scale. When the logging policy is sharp, weights exceed 10 or 100. Right: 95% confidence intervals for IPS, clipped IPS (capped at $M = 5$), SNIPS, the Direct Method (DM), and Doubly Robust (DR). The direct method's interval is narrow but misses $V(\pi)$ when the reward model is biased (0.82 against 0.761 at the defaults). Doubly Robust removes that bias in expectation, but on one log it still scatters about $V(\pi)$ with an interval about as wide as SNIPS's (0.67 at the defaults); change the log draw seed to see it move while DM stays put. Clipping at $M = 5$ discards most of the value carried by large weights (0.18 at the defaults)."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildWeights} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildEstimates} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · The clipping trade-off ───────────────────────────────────────────────────────────────────────────────────

type Method = 'clip' | 'switch'
const METHODS: { value: Method; label: string }[] = [
  { value: 'clip', label: 'Clipped IPS ($w \\le M$)' },
  { value: 'switch', label: 'Switch-DR (use model above $\\tau$)' },
]

export function ClippingTradeoffExplorer() {
  const tk = useTokens()
  const [sharpness, setSharpness] = useState(3.5)
  const [method, setMethod] = useState<Method>('clip')
  const n = 300
  const logs = 30
  const seed = 0

  const sweep = useMemo(() => {
    const p = banditProblem(keyFromPath(seed, 'ope', 'problem'), {
      n,
      loggingSharpness: sharpness,
      exploration: 0.02,
      modelError: 0.6,
      modelBias: 0.5,
    })
    const logged = Array.from({ length: logs }, (_, r) => logBandit(keyFromPath(seed, 'ope', 'logs', r), p))
    const policies = policiesOf(p)
    // Thresholds from 0.1 to 1000, so the log axis starts and ends on a decade.
    const caps = Array.from({ length: 20 }, (_, i) => 10 ** (-1 + (4 * i) / 19))
    const bias2: number[] = []
    const variance: number[] = []
    const mse: number[] = []
    for (const M of caps) {
      const v = logged.map((L) =>
        method === 'clip'
          ? clippedIps(L, policies.target, { maxWeight: M }).value
          : switchDoublyRobust(L, policies.target, policies.model, M),
      )
      const m = meanOf(v)
      const s = sdOf(v)
      bias2.push((m - p.trueValue) ** 2)
      variance.push(s * s)
      mse.push((m - p.trueValue) ** 2 + s * s)
    }
    const plain = logged.map(
      (L) => (method === 'clip' ? ips(L, policies.target) : doublyRobust(L, policies.target, policies.model)).value,
    )
    const plainMse = (meanOf(plain) - p.trueValue) ** 2 + sdOf(plain) ** 2
    return { caps, bias2, variance, mse, plainMse }
  }, [sharpness, method, n, logs, seed])

  const { caps, bias2, variance, mse, plainMse } = sweep
  const best = mse.indexOf(Math.min(...mse))
  const plainName = method === 'clip' ? 'unclipped IPS ($M = \\infty$)' : 'DR ($\\tau = \\infty$)'
  const errRange = useHeldRange(decadeRange([...bias2, ...variance, ...mse, plainMse]), `${method}/${sharpness}`)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Bias$^2$', x: caps, y: bias2, colour: tk.tab0, width: 2 },
            { name: 'Variance', x: caps, y: variance, colour: tk.tab1, width: 2 },
            { name: 'MSE', x: caps, y: mse, colour: tk.fg, width: 2, markers: true },
          ]),
          referenceLines({ y: [{ value: plainMse, label: plainName }] }, { colour: tk.muted, dash: 'dashed' }),
          points([{ name: 'Optimal threshold', x: [caps[best]], y: [mse[best]], colour: tk.tab2, size: 9 }]),
        ],
        {
          figure: fig,
          x: {
            label: method === 'clip' ? 'Clipping threshold $M$' : 'Switch threshold $\\tau$',
            scale: 'log',
            limits: [caps[0], caps[caps.length - 1]],
          },
          y: { label: 'Squared error', scale: 'log', limits: errRange },
        },
      ),
    [caps, bias2, variance, mse, plainMse, plainName, best, method, errRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Weight clipping trades variance for bias"
      purpose="Capping importance weights at M prevents rare rounds from blowing up estimator variance, at the cost of downward bias on value. The mean squared error is minimized at an intermediate threshold M*."
      controls={
        <ControlPanel title="Estimator & logging" columns={2} collapsible={false}>
          <Select label="Method" value={method} onChange={setMethod} options={METHODS} />
          <NumberField
            label="Logging sharpness $\beta_0$"
            value={sharpness}
            onChange={setSharpness}
            min={1}
            max={5}
            step={0.5}
            ladder={[1.5, 3, 4.5]}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'Best threshold', value: fmt(caps[best]) },
        { label: 'MSE at optimal threshold', value: fmt(mse[best]) },
        { label: `MSE of ${plainName}`, value: fmt(plainMse) },
      ]}
      caption="Squared bias, variance, and MSE across 30 repeated log draws as a function of the weight threshold (log-log scale). Low thresholds suffer high bias; high thresholds suffer extreme variance. The green point marks the threshold of least MSE, the best bias-variance compromise. Once the threshold passes the largest weight, clipping changes nothing and the squared bias is that of the mean of 30 unbiased estimates, a sampling error that is tiny for these logs (about $10^{-8}$ with clipped IPS), not zero."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
