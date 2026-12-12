import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { categorical, Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/*
 * A recommender with C = 4 contexts (viewed products, drawn uniformly) and K = 6 candidate items. Each (context, item)
 * cell has a true click rate MU. The production policy is a softmax over item popularity only, with a skew β; the new
 * policy is a softmax over the true click rates, so it recommends different items in each context.
 *
 * Every estimator is a function of the per-cell impression counts N and click counts S of a log, so the simulation
 * stores only those. Changing the clip threshold or the reward model then costs a few hundred operations per log.
 */
const MU = [
  [0.1, 0.08, 0.3, 0.05, 0.12, 0.04],
  [0.12, 0.1, 0.06, 0.28, 0.05, 0.08],
  [0.09, 0.11, 0.07, 0.06, 0.25, 0.1],
  [0.11, 0.09, 0.05, 0.07, 0.06, 0.32],
]
const C = MU.length
const K = MU[0].length
const POPULARITY = [1, 0.8, 0.3, 0.2, 0.1, 0]
const REPS = 200
const SIZES = ['200', '1000', '5000'] as const
type Size = (typeof SIZES)[number]
const M_MAX = 100
const M_GRID = Array.from({ length: 41 }, (_, i) => 1 + (i * (M_MAX - 1)) / 40)

function softmax(s: number[]): number[] {
  const top = Math.max(...s)
  const e = s.map((v) => Math.exp(v - top))
  const z = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / z)
}

const TARGET = MU.map((row) => softmax(row.map((m) => 15 * m)))
const TRUE_VALUE = TARGET.reduce((acc, p, x) => acc + p.reduce((s, q, a) => s + q * MU[x][a], 0), 0) / C
/** Ignores the context: each item's click rate averaged over contexts. */
const WRONG = MU[0].map((_, a) => MU.reduce((s, row) => s + row[a], 0) / C)

type Log = { N: number[][]; S: number[][] }

function simulate(n: number, logging: number[], seed: number): Log[] {
  return Array.from({ length: REPS }, (_, j) => {
    const r = new Generator(keyFromPath(0, seed * 7919 + j * 104729 + 17))
    // One draw per impression: the page x (uniform), the logged item a ~ π₀ and the click.
    const page = toFlat(r.uniform([n]))
    const action = toFlat(categorical(r.nextKey(), logging, [n]))
    const click = toFlat(r.uniform([n]))
    const N = MU.map(() => new Array<number>(K).fill(0))
    const S = MU.map(() => new Array<number>(K).fill(0))
    for (let i = 0; i < n; i++) {
      const x = Math.floor(page[i] * C)
      const a = action[i]
      N[x][a]++
      if (click[i] < MU[x][a]) S[x][a]++
    }
    return { N, S }
  })
}

const SIZE_OPTIONS: { value: Size; label: string }[] = SIZES.map((v) => ({
  value: v,
  label: Number(v).toLocaleString(),
}))
const snapClip = (v: number) => Math.min(M_MAX, Math.max(1, Math.round(v / 0.5) * 0.5))
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** An axis range that only grows. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

type Key = 'ips' | 'cips' | 'snips' | 'dm' | 'dr'
const ESTIMATORS: { key: Key; label: string }[] = [
  { key: 'ips', label: 'IPS' },
  { key: 'cips', label: 'clipped IPS' },
  { key: 'snips', label: 'SNIPS' },
  { key: 'dm', label: 'direct method' },
  { key: 'dr', label: 'doubly robust' },
]

/** The five estimates from one log's cell counts, for weights w[x][a] and reward model muHat[x][a]. */
function estimates(log: Log, n: number, w: number[][], muHat: number[][], clip: number): Record<Key, number> {
  let ips = 0
  let cips = 0
  let sw = 0
  let dm = 0
  let correction = 0
  for (let x = 0; x < C; x++) {
    let nx = 0
    for (let a = 0; a < K; a++) {
      const N = log.N[x][a]
      const S = log.S[x][a]
      nx += N
      ips += w[x][a] * S
      cips += Math.min(w[x][a], clip) * S
      sw += w[x][a] * N
      correction += w[x][a] * (S - muHat[x][a] * N)
    }
    dm += nx * TARGET[x].reduce((s, p, a) => s + p * muHat[x][a], 0)
  }
  return { ips: ips / n, cips: cips / n, snips: sw > 0 ? ips / sw : 0, dm: dm / n, dr: (dm + correction) / n }
}

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length
const summary = (xs: number[]) => {
  const m = mean(xs)
  const sd = Math.sqrt(mean(xs.map((v) => (v - m) ** 2)))
  return { bias: m - TRUE_VALUE, sd, rmse: Math.sqrt((m - TRUE_VALUE) ** 2 + sd ** 2) }
}

/**
 * Sampling distributions of five counterfactual estimators of a new recommender's click rate, from simulated logs of a
 * production recommender, with a draggable clip threshold.
 */
export function EstimatorLab() {
  const t = useTokens()
  const { values, set } = useParams({ skew: 3, misspec: 1, clip: 10, size: '1000' as Size, seed: 1 })
  const { skew, misspec, clip, size, seed } = values
  const n = Number(size)

  const logging = useMemo(() => softmax(POPULARITY.map((s) => skew * s)), [skew])
  const weights = useMemo(() => TARGET.map((p) => p.map((q, a) => q / logging[a])), [logging])
  const logs = useMemo(() => simulate(n, logging, seed), [n, logging, seed])
  const muHat = useMemo(() => MU.map((row) => row.map((m, a) => (1 - misspec) * m + misspec * WRONG[a])), [misspec])

  const reps = useMemo(
    () => logs.map((log) => estimates(log, n, weights, muHat, clip)),
    [logs, n, weights, muHat, clip],
  )
  // Clipped IPS over a grid of thresholds: only the clipped sum depends on M.
  const clipCurve = useMemo(
    () =>
      M_GRID.map((M) => {
        const xs = logs.map((log) => {
          let s = 0
          for (let x = 0; x < C; x++) for (let a = 0; a < K; a++) s += Math.min(weights[x][a], M) * log.S[x][a]
          return s / n
        })
        return summary(xs)
      }),
    [logs, weights, n],
  )

  const stats = Object.fromEntries(ESTIMATORS.map(({ key }) => [key, summary(reps.map((r) => r[key]))])) as Record<
    Key,
    ReturnType<typeof summary>
  >
  const productionCtr = logging.reduce((s, p, a) => s + p * mean(MU.map((row) => row[a])), 0)
  const maxWeight = Math.max(...weights.flat())

  const estimateRange = useHeldRange(
    niceRange(
      padRange(
        extentOf([...reps.flatMap((r) => ESTIMATORS.map(({ key }) => r[key])), TRUE_VALUE, productionCtr]) ?? [0, 0.3],
        0.04,
      ),
    ),
  )
  const errorTop = useHeldRange([
    0,
    niceRange(
      padRange(
        extentOf([...clipCurve.flatMap((s) => [s.rmse, s.sd, Math.abs(s.bias)]), stats.ips.rmse, stats.snips.rmse]) ?? [
          0, 0.1,
        ],
        0.04,
      ),
    )[1],
  ])

  const buildStrip = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            ESTIMATORS.map(({ key, label }, i) => ({
              name: label,
              x: reps.map((_, j) => i + 1 + 0.6 * (((j * 0.618034) % 1) - 0.5)),
              y: reps.map((r) => r[key]),
              colour: slotColour(t, i),
              size: 5,
              opacity: 0.7,
            })),
          ),
          lines([
            { name: 'true value V(π)', x: [0.5, 5.5], y: [TRUE_VALUE, TRUE_VALUE], colour: t.fg, dash: 'dashed' },
            {
              name: 'production CTR V(π₀)',
              x: [0.5, 5.5],
              y: [productionCtr, productionCtr],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'estimator', limits: [0.5, 5.5] },
          y: { label: 'estimated click rate', limits: estimateRange },
        },
      ),
    [reps, productionCtr, estimateRange, t],
  )
  const buildTradeOff = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'CIPS RMSE', x: M_GRID, y: clipCurve.map((s) => s.rmse), colour: t.tab1 },
            { name: 'CIPS |bias|', x: M_GRID, y: clipCurve.map((s) => Math.abs(s.bias)), colour: t.tab5 },
            { name: 'CIPS sd', x: M_GRID, y: clipCurve.map((s) => s.sd), colour: t.tab6 },
            { name: 'IPS RMSE', x: [1, M_MAX], y: [stats.ips.rmse, stats.ips.rmse], colour: t.tab0, dash: 'dashed' },
            {
              name: 'SNIPS RMSE',
              x: [1, M_MAX],
              y: [stats.snips.rmse, stats.snips.rmse],
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'clip threshold M', limits: [1, M_MAX] }, y: { label: 'error', limits: errorTop } },
      ),
    [clipCurve, stats.ips.rmse, stats.snips.rmse, errorTop, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Counterfactual estimator lab"
      controls={
        <>
          <NumberField
            label="propensity skew β"
            value={skew}
            onChange={(v) => set({ skew: v })}
            min={0}
            max={5}
            step={0.1}
          />
          <NumberField
            label="reward-model misspecification"
            value={misspec}
            onChange={(v) => set({ misspec: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="clip threshold M"
            value={clip}
            onChange={(v) => set({ clip: v })}
            min={1}
            max={M_MAX}
            step={0.5}
          />
          <Choice
            label="impressions per log n"
            value={size}
            options={SIZE_OPTIONS}
            onChange={(v) => set({ size: v })}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'true value V(π)', value: formatNumber(TRUE_VALUE) },
        { label: 'production CTR V(π₀)', value: formatNumber(productionCtr) },
        {
          label: 'smallest propensity, largest weight',
          value: `${formatNumber(Math.min(...logging))}, ${formatNumber(maxWeight)}`,
        },
        ...ESTIMATORS.map(({ key, label }) => ({
          label: `${label}: bias, sd, RMSE`,
          value: `${formatNumber(stats[key].bias)}, ${formatNumber(stats[key].sd)}, ${formatNumber(stats[key].rmse)}`,
        })),
      ]}
      caption="A production recommender shows one of six items on each of four product pages, with probabilities set by item popularity alone; the propensity skew β sharpens them. A new recommender, which follows the true click rates, is evaluated from 200 simulated logs. Top: the 200 estimates from each estimator against the true click rate of the new recommender (dashed ink) and the production click rate (dashed grey), which is what the log’s own average reports. Bottom: bias, spread and RMSE of clipped IPS as the clip threshold M varies; drag the guide to set M. The reward model used by the direct method and doubly robust blends the true click rates with a model that ignores the page; misspecification 1 is the page-blind model. Raise the skew and IPS spreads out; clip hard and the estimate falls below the truth; misspecify the model and the direct method is confidently wrong while doubly robust stays centred."
    >
      <div className="grid gap-4">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildStrip} />
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.4}
          build={buildTradeOff}
          overlay={
            <DraggableLine
              axis="x"
              value={clip}
              onChange={(v) => set({ clip: snapClip(v) })}
              min={1}
              max={M_MAX}
              step={0.5}
              label="M"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
