import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ALGORITHMS, DEFAULT_TUNING, checkpoints, makePolicy, type AlgorithmId } from '../_shared/bandits'
import { seededRand } from '../_shared/rand'
import { ndtr } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { slotColour, zeroRange } from '../../_shared/figure-helpers'

type DesignId = 'uniform' | 'etc' | 'ucb1' | 'ts' | 'tsfloor'
/** Designs that are algorithms of the category keep that algorithm's colour slot; the floored variant takes a free one. */
const slotOf = (id: AlgorithmId) => ALGORITHMS.find((a) => a.id === id)!.slot
const DESIGNS: { id: DesignId; label: string; slot: number }[] = [
  { id: 'uniform', label: 'A/B test (50/50)', slot: slotOf('uniform') },
  { id: 'etc', label: 'A/B test, then ship', slot: slotOf('etc') },
  { id: 'ucb1', label: 'UCB1', slot: slotOf('ucb1') },
  { id: 'ts', label: 'Thompson sampling', slot: slotOf('ts') },
  { id: 'tsfloor', label: 'Thompson, 10% floor per arm', slot: 5 },
]
const HORIZONS = ['2000', '10000', '30000'] as const
type Horizon = (typeof HORIZONS)[number]
const Z_ALPHA = 1.96
const Z_POWER = 0.8416

type Curves = { t: number[]; regret: number[]; se: number[]; power: number }

/** Per-arm sample size of a two-sided 5% test with 80% power for the difference pB − pA. */
function abSampleSize(pA: number, pB: number): number {
  const v = pA * (1 - pA) + pB * (1 - pB)
  return Math.ceil(((Z_ALPHA + Z_POWER) ** 2 * v) / (pB - pA) ** 2)
}

/**
 * Runs one design on two Bernoulli arms and averages, over seeded runs, the cumulative regret and the standard error
 * √(pA(1 − pA)/N_A + pB(1 − pB)/N_B) that the final allocation gives the estimated difference.
 */
function simulateDesign(id: DesignId, pA: number, pB: number, horizon: number, seed: number): Curves {
  const means = [pA, pB]
  const best = Math.max(pA, pB)
  const gap = Math.abs(pB - pA)
  const ts = checkpoints(horizon, 120)
  const regret = new Array<number>(ts.length).fill(0)
  const se = new Array<number>(ts.length).fill(0)
  // Fewer runs for long horizons keep a redraw under a few hundred milliseconds.
  const runs = horizon > 10000 ? 8 : 16
  let power = 0
  const m = Math.min(Math.floor(horizon / 2), abSampleSize(pA, pB))
  for (let run = 0; run < runs; run++) {
    const env = seededRand(seed * 7919 + run)
    const agent = seededRand(seed * 104729 + run + 1)
    const base: AlgorithmId = id === 'tsfloor' ? 'ts' : id
    const policy = makePolicy(base, 2, { ...DEFAULT_TUNING, etcM: m }, agent)
    let cum = 0
    let next = 0
    for (let t = 1; t <= horizon; t++) {
      // The floor keeps each arm's assignment probability at 10% or more: with probability 0.2, pick uniformly.
      const a = id === 'tsfloor' && agent.uniform() < 0.2 ? (agent.uniform() < 0.5 ? 0 : 1) : policy.choose(t)
      policy.update(a, env.uniform() < means[a] ? 1 : 0)
      cum += best - means[a]
      if (t === ts[next]) {
        const [nA, nB] = policy.n
        const s = Math.sqrt((pA * (1 - pA)) / Math.max(nA, 1) + (pB * (1 - pB)) / Math.max(nB, 1))
        regret[next] += cum
        se[next] += s
        if (t === horizon) power += item(ndtr(gap / s - Z_ALPHA))
        next++
      }
    }
  }
  return { t: ts, regret: regret.map((v) => v / runs), se: se.map((v) => v / runs), power: power / runs }
}

/** Whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): [number, number] {
  const pos = values.filter((v) => v > 0 && Number.isFinite(v))
  if (pos.length === 0) return [1e-3, 1]
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}

/**
 * Regret against estimation precision on a two-arm conversion test: each design's cumulative regret, and the standard
 * error its allocation gives the estimated lift.
 */
export function RegretVsEstimation() {
  const t = useTokens()
  const { values, set } = useParams({
    base: 0.1,
    lift: 0.01,
    horizon: '10000' as Horizon,
    seed: 1,
    // One switch per design; UCB1 starts off.
    on: DESIGNS.map((d) => (d.id !== 'ucb1') as boolean),
  })
  const enabled = DESIGNS.filter((_, i) => values.on[i]).map((d) => d.id)

  const pA = values.base
  const pB = Math.min(0.99, pA + values.lift)
  const T = Number(values.horizon)
  const seed = values.seed
  const activeKey = enabled.join(',')
  const results = useMemo(
    () =>
      new Map(
        (activeKey ? (activeKey.split(',') as DesignId[]) : []).map(
          (id) => [id, simulateDesign(id, pA, pB, T, seed)] as const,
        ),
      ),
    [activeKey, pA, pB, T, seed],
  )
  const active = useMemo(() => DESIGNS.filter((d) => results.has(d.id)), [results])
  const needed = (pB - pA) / (Z_ALPHA + Z_POWER)

  const regretY = useHeldRange(zeroRange([...results.values()].flatMap((r) => r.regret)))
  const buildRegret = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = active.map((d) => {
        const r = results.get(d.id)
        return { name: d.label, x: r?.t ?? [], y: r?.regret ?? [], colour: slotColour(t, d.slot), width: 2 }
      })
      return cartesian(curves.length > 0 ? [lines(curves)] : [], {
        figure: fig,
        x: { label: 'users $t$', limits: [0, T] },
        y: { label: 'lost conversions', limits: regretY },
      })
    },
    [active, results, T, regretY, t],
  )

  const seY = useHeldRange(decades([...[...results.values()].flatMap((r) => r.se), needed]))
  const buildSe = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = active.map((d) => {
        const r = results.get(d.id)
        return { name: d.label, x: r?.t ?? [], y: r?.se ?? [], colour: slotColour(t, d.slot), width: 2 }
      })
      curves.push({ name: 'SE for 80% power', x: [0, T], y: [needed, needed], colour: t.fg, dash: 'dashed', width: 2 })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'users $t$', limits: [0, T] },
        y: { label: 'SE of the lift', scale: 'log', limits: seY },
      })
    },
    [active, results, T, needed, seY, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Earning against learning"
      caption="Two arms with conversion rates $p_A$ and $p_B = p_A + \text{lift}$. Left: cumulative regret, the conversions lost to showing the worse arm, averaged over seeded runs. Right: the standard error of the estimated lift that each design's allocation provides, on a log scale. The 50/50 test pays regret at a constant rate and reaches the precision needed for 80% power at the planned sample size (ETC ships the winner there). The bandits pay far less regret but starve the worse arm, so their standard error stalls well above the dashed line: they rarely have the data to show the lift is real. The floor on each arm's assignment probability buys back some precision at the cost of some regret."
      controls={
        <>
          <NumberField
            label="conversion rate $p_A$"
            value={pA}
            onChange={(v) => set({ base: v })}
            min={0.02}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="lift $p_B - p_A$"
            value={values.lift}
            onChange={(v) => set({ lift: v })}
            min={0.002}
            max={0.05}
            step={0.001}
            format={(v) => v.toFixed(3)}
          />
          <Choice
            label="users $T$"
            value={values.horizon}
            options={HORIZONS.map((v) => ({ value: v, label: Number(v).toLocaleString() }))}
            onChange={(v) => set({ horizon: v })}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
          {DESIGNS.map((d, i) => (
            <Toggle
              key={d.id}
              label={d.label}
              value={values.on[i] ?? false}
              onChange={(v) => set({ on: values.on.map((o, j) => (j === i ? v : o)) })}
            />
          ))}
        </>
      }
      readouts={[
        { label: 'planned A/B size per arm', value: abSampleSize(pA, pB).toLocaleString() },
        ...active.map((d) => {
          const r = results.get(d.id)
          return {
            label: `${d.label}: regret, SE, power`,
            value: r
              ? `${formatNumber(r.regret.at(-1) ?? NaN)}, ${formatNumber(r.se.at(-1) ?? NaN)}, ${Math.round(100 * r.power)}%`
              : '–',
          }
        }),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 280} build={buildRegret} />
        <ResponsiveChart aspect={360 / 280} build={buildSe} />
      </div>
    </FigureFrame>
  )
}
