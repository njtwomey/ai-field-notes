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
import { ALGORITHMS, checkpoints, sampleBeta, type Rand } from '../_shared/bandits'
import { seededRand } from '../_shared/rand'
import { slotColour, zeroRange } from '../../_shared/figure-helpers'

const HORIZON = 5000
const RUNS = 10
/** Exploration constant ξ of the discounted and sliding-window indices, slightly above 1/2 as in the analysis. */
const XI = 0.6

type Scenario = 'abrupt' | 'drift'
type PolicyId = 'ucb1' | 'ts' | 'ducb' | 'swucb'
const slotOf = (id: 'ucb1' | 'ts') => ALGORITHMS.find((a) => a.id === id)!.slot
const POLICIES: { id: PolicyId; label: string; slot: number }[] = [
  { id: 'ucb1', label: 'UCB1', slot: slotOf('ucb1') },
  { id: 'ts', label: 'Thompson sampling', slot: slotOf('ts') },
  { id: 'ducb', label: 'discounted UCB', slot: 5 },
  { id: 'swucb', label: 'sliding-window UCB', slot: 4 },
]

/** Means of the two arms at round t: they swap at evenly spaced change points, or oscillate smoothly. */
function meansAt(t: number, scenario: Scenario, changes: number, gap: number): [number, number] {
  if (scenario === 'abrupt') {
    const segment = Math.floor(((t - 1) * (changes + 1)) / HORIZON)
    const hi = 0.5 + gap / 2
    const lo = 0.5 - gap / 2
    return segment % 2 === 0 ? [hi, lo] : [lo, hi]
  }
  const d = (gap / 2) * Math.cos((Math.PI * (changes + 1) * (t - 1)) / HORIZON)
  return [0.5 + d, 0.5 - d]
}

type Chooser = { choose: (t: number) => number; update: (arm: number, reward: number) => void }

function makeChooser(id: PolicyId, gamma: number, tau: number, r: Rand): Chooser {
  const k = 2
  const n = [0, 0]
  const s = [0, 0]
  // Sliding window: the last tau (arm, reward) pairs in a ring buffer, with running counts and sums.
  const armsBuf = new Int8Array(tau).fill(-1)
  const rewBuf = new Float64Array(tau)
  let head = 0
  const argmax = (v: number[]) => (v[1] > v[0] ? 1 : 0)
  return {
    choose: (t) => {
      if (id === 'ts') return argmax(n.map((c, i) => sampleBeta(1 + s[i], 1 + c - s[i], r)))
      const unseen = n.findIndex((c) => c < 1e-9)
      if (unseen >= 0) return unseen
      if (id === 'ucb1') return argmax(n.map((c, i) => s[i] / c + Math.sqrt((2 * Math.log(t)) / c)))
      if (id === 'ducb') {
        const total = n[0] + n[1]
        return argmax(n.map((c, i) => s[i] / c + 2 * Math.sqrt((XI * Math.log(total)) / c)))
      }
      const horizon = Math.min(t, tau)
      return argmax(n.map((c, i) => s[i] / c + Math.sqrt((XI * Math.log(horizon)) / c)))
    },
    update: (arm, reward) => {
      if (id === 'ducb') {
        for (let i = 0; i < k; i++) {
          n[i] *= gamma
          s[i] *= gamma
        }
      } else if (id === 'swucb') {
        const old = armsBuf[head]
        if (old >= 0) {
          n[old] -= 1
          s[old] -= rewBuf[head]
        }
        armsBuf[head] = arm
        rewBuf[head] = reward
        head = (head + 1) % tau
      }
      n[arm] += 1
      s[arm] += reward
    },
  }
}

/** Mean cumulative dynamic regret Σ (max_i μ_i(t) − μ_{A_t}(t)) over seeded runs; every policy sees the same draws. */
function simulate(
  id: PolicyId,
  scenario: Scenario,
  changes: number,
  gap: number,
  gamma: number,
  tau: number,
  seed: number,
) {
  const ts = checkpoints(HORIZON, 200)
  const regret = new Array<number>(ts.length).fill(0)
  for (let run = 0; run < RUNS; run++) {
    const env = seededRand(seed * 7919 + run)
    const policy = makeChooser(id, gamma, tau, seededRand(seed * 104729 + run + 1))
    let cum = 0
    let next = 0
    for (let t = 1; t <= HORIZON; t++) {
      const mu = meansAt(t, scenario, changes, gap)
      const u = env.uniform()
      const a = policy.choose(t)
      policy.update(a, u < mu[a] ? 1 : 0)
      cum += Math.max(mu[0], mu[1]) - mu[a]
      if (t === ts[next]) regret[next++] += cum
    }
  }
  return { t: ts, regret: regret.map((v) => v / RUNS) }
}

const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'abrupt', label: 'abrupt swaps' },
  { value: 'drift', label: 'smooth drift' },
]

/** Two arms whose means change over time, and the dynamic regret of stationary and forgetting UCB policies. */
export function NonStationary() {
  const t = useTokens()
  const { values, set } = useParams({
    scenario: 'abrupt' as Scenario,
    changes: 3,
    gap: 0.3,
    memory: 300,
    windowSize: 300,
    seed: 1,
    on: POLICIES.map(() => true as boolean),
  })
  const { scenario, changes, gap, seed } = values

  const gamma = 1 - 1 / values.memory
  const tau = values.windowSize
  const activeKey = POLICIES.filter((_, i) => values.on[i])
    .map((p) => p.id)
    .join(',')
  const results = useMemo(
    () =>
      new Map(
        (activeKey ? (activeKey.split(',') as PolicyId[]) : []).map(
          (id) => [id, simulate(id, scenario, changes, gap, gamma, tau, seed)] as const,
        ),
      ),
    [activeKey, scenario, changes, gap, gamma, tau, seed],
  )
  const active = useMemo(() => POLICIES.filter((p) => results.has(p.id)), [results])

  const means = useMemo(() => {
    const ts = checkpoints(HORIZON, 400)
    const mu = ts.map((v) => meansAt(v, scenario, changes, gap))
    return { t: ts, arm1: mu.map((m) => m[0]), arm2: mu.map((m) => m[1]) }
  }, [scenario, changes, gap])

  // Garivier and Moulines' tuning for Υ breakpoints, with rewards in [0, 1] (B = 1).
  const breaks = Math.max(1, changes)
  const tunedTau = 2 * Math.sqrt((HORIZON * Math.log(HORIZON)) / breaks)
  const tunedMemory = 4 * Math.sqrt(HORIZON / breaks)

  const buildMeans = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'arm 1 mean', x: means.t, y: means.arm1, colour: t.fg, width: 2 },
            { name: 'arm 2 mean', x: means.t, y: means.arm2, colour: t.fg, width: 2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'round $t$', limits: [0, HORIZON] }, y: { label: 'mean', limits: [0, 1] } },
      ),
    [means, t],
  )

  const regretY = useHeldRange(zeroRange([...results.values()].flatMap((r) => r.regret)))
  const buildRegret = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = active.map((p) => {
        const r = results.get(p.id)
        return { name: p.label, x: r?.t ?? [], y: r?.regret ?? [], colour: slotColour(t, p.slot), width: 2 }
      })
      return cartesian(curves.length > 0 ? [lines(curves)] : [], {
        figure: fig,
        x: { label: 'round $t$', limits: [0, HORIZON] },
        y: { label: 'dynamic regret', limits: regretY },
      })
    },
    [active, results, regretY, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forgetting in a changing bandit"
      caption={`Two Bernoulli arms whose means swap at change points, or drift smoothly (top). Bottom: cumulative dynamic regret, measured against the best arm at each round, averaged over ${RUNS} seeded runs. UCB1 and Thompson sampling accumulate evidence for ever, so after each swap they keep pulling the formerly best arm until the new data outweigh the old; their regret jumps at every change. Discounted UCB weights a reward observed $s$ rounds ago by $\\gamma^s$, with memory $1/(1 - \\gamma)$; sliding-window UCB uses only the last $\\tau$ rounds. Too long a memory reacts slowly; too short a memory keeps re-exploring even when nothing changes.`}
      controls={
        <>
          <Choice label="change" value={scenario} options={SCENARIOS} onChange={(v) => set({ scenario: v })} />
          <NumberField
            label="change points (or half-cycles − 1)"
            value={changes}
            onChange={(v) => set({ changes: v })}
            min={0}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="gap between the arms"
            value={gap}
            onChange={(v) => set({ gap: v })}
            min={0.05}
            max={0.8}
            step={0.01}
          />
          <NumberField
            label="discount memory $1/(1 - \gamma)$"
            value={values.memory}
            onChange={(v) => set({ memory: v })}
            min={20}
            max={3000}
            step={10}
            integer
            ladder={[50, 100, 300, 1000]}
          />
          <NumberField
            label="window $\tau$"
            value={values.windowSize}
            onChange={(v) => set({ windowSize: v })}
            min={20}
            max={3000}
            step={10}
            integer
            ladder={[50, 100, 300, 1000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
          {POLICIES.map((p, i) => (
            <Toggle
              key={p.id}
              label={p.label}
              value={values.on[i] ?? false}
              onChange={(v) => set({ on: values.on.map((o, j) => (j === i ? v : o)) })}
            />
          ))}
        </>
      }
      readouts={[
        ...active.map((p) => ({
          label: `${p.label}: regret`,
          value: formatNumber(results.get(p.id)?.regret.at(-1) ?? NaN),
        })),
        { label: 'tuned window $2\\sqrt{T \\ln T / \\Upsilon}$', value: formatNumber(tunedTau) },
        { label: 'tuned memory $4\\sqrt{T / \\Upsilon}$', value: formatNumber(tunedMemory) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 120} narrowAspect={3} build={buildMeans} />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={buildRegret} />
      </div>
    </FigureFrame>
  )
}
