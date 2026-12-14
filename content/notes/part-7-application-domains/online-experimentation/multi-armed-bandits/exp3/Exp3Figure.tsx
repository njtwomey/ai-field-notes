import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import { ALGORITHMS, checkpoints, sampleBeta, type Rand } from '../_shared/bandits'
import { seededRand } from '../_shared/rand'
import { slotColour } from '../../_shared/figure-helpers'

const K = 3
const HORIZON = 3000
const RUNS = 10
type Scenario = 'adversary' | 'stochastic' | 'switch'
type PolicyId = 'exp3' | 'ucb1' | 'ts'
const slotOf = (id: 'ucb1' | 'ts') => ALGORITHMS.find((a) => a.id === id)!.slot
const POLICIES: { id: PolicyId; label: string; slot: number }[] = [
  { id: 'exp3', label: 'EXP3', slot: 5 },
  { id: 'ucb1', label: 'UCB1', slot: slotOf('ucb1') },
  { id: 'ts', label: 'Thompson sampling', slot: slotOf('ts') },
]
const ARM_SLOTS = [2, 3, 6]

/**
 * The reward table x[t][i] of one run, fixed before play (an oblivious adversary). "adversary" simulates UCB1, which is
 * deterministic, and gives 0 to the arm it is about to pull and 1 to every other arm.
 */
function rewardTable(scenario: Scenario, r: Rand): Uint8Array[] {
  const table: Uint8Array[] = []
  if (scenario === 'adversary') {
    const n = new Array<number>(K).fill(0)
    for (let t = 1; t <= HORIZON; t++) {
      let arm = n.findIndex((c) => c === 0)
      if (arm < 0) {
        // UCB1 only ever sees rewards of 0, so its index is the bonus alone.
        const index = n.map((c) => Math.sqrt((2 * Math.log(t)) / c))
        arm = index.indexOf(Math.max(...index))
      }
      n[arm] += 1
      table.push(Uint8Array.from({ length: K }, (_, i) => (i === arm ? 0 : 1)))
    }
    return table
  }
  for (let t = 1; t <= HORIZON; t++) {
    const late = scenario === 'switch' && t > 0.4 * HORIZON
    const mu = late ? [0.3, 0.5, 0.7] : [0.7, 0.5, 0.3]
    table.push(Uint8Array.from(mu, (m) => (r.uniform() < m ? 1 : 0)))
  }
  return table
}

type Play = { regret: number[]; probs?: number[][] }

/** Plays one policy on a fixed table; regret at each checkpoint is against the best fixed arm up to that round. */
function play(id: PolicyId, table: Uint8Array[], eta: number, r: Rand, ts: number[], record: boolean): Play {
  const n = new Array<number>(K).fill(0)
  const s = new Array<number>(K).fill(0)
  const lossHat = new Array<number>(K).fill(0)
  const totals = new Array<number>(K).fill(0)
  const regret: number[] = []
  const probs: number[][] = []
  let earned = 0
  let next = 0
  for (let t = 1; t <= HORIZON; t++) {
    const x = table[t - 1]
    let arm: number
    let p: number[] = []
    if (id === 'exp3') {
      const low = Math.min(...lossHat)
      const w = lossHat.map((l) => Math.exp(-eta * (l - low)))
      const z = w.reduce((a, b) => a + b, 0)
      p = w.map((v) => v / z)
      // Inverse-cdf draw from p.
      let u = r.uniform() - p[0]
      arm = 0
      while (u > 0 && arm < K - 1) u -= p[++arm]
      // Importance-weighted loss estimate: unbiased for 1 − x, and never negative.
      lossHat[arm] += (1 - x[arm]) / p[arm]
    } else if (id === 'ucb1') {
      arm = n.findIndex((c) => c === 0)
      if (arm < 0) {
        const index = n.map((c, i) => s[i] / c + Math.sqrt((2 * Math.log(t)) / c))
        arm = index.indexOf(Math.max(...index))
      }
    } else {
      const draws = n.map((c, i) => sampleBeta(1 + s[i], 1 + c - s[i], r))
      arm = draws.indexOf(Math.max(...draws))
    }
    n[arm] += 1
    s[arm] += x[arm]
    earned += x[arm]
    for (let i = 0; i < K; i++) totals[i] += x[i]
    if (t === ts[next]) {
      regret.push(Math.max(...totals) - earned)
      if (record && id === 'exp3') probs.push(p)
      next++
    }
  }
  return record && id === 'exp3' ? { regret, probs } : { regret }
}

const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'adversary', label: 'built against UCB1' },
  { value: 'stochastic', label: 'stochastic' },
  { value: 'switch', label: 'best arm switches at 40%' },
]

/** EXP3 against UCB1 and Thompson sampling on a sequence built to defeat UCB1, a stochastic one and a switching one. */
export function Exp3Figure() {
  const t = useTokens()
  const { values, set } = useParams({ scenario: 'adversary' as Scenario, etaScale: 1, seed: 1 })
  const { scenario, seed } = values

  const baseEta = Math.sqrt((2 * Math.log(K)) / (K * HORIZON))
  const eta = baseEta * values.etaScale
  const result = useMemo(() => {
    const ts = checkpoints(HORIZON, 200)
    const sums = new Map(POLICIES.map((p) => [p.id, new Array<number>(ts.length).fill(0)] as const))
    let probs: number[][] = []
    for (let run = 0; run < RUNS; run++) {
      const table = rewardTable(scenario, seededRand(seed * 7919 + run))
      for (const p of POLICIES) {
        const out = play(p.id, table, eta, seededRand(seed * 104729 + run + 1), ts, run === 0)
        const acc = sums.get(p.id)
        if (acc) out.regret.forEach((v, j) => (acc[j] += v / RUNS))
        if (out.probs) probs = out.probs
      }
    }
    return { ts, sums, probs }
  }, [scenario, eta, seed])

  const bound = useMemo(() => result.ts.map((v) => Math.sqrt(2 * v * K * Math.log(K))), [result.ts])
  const regretY = useHeldRange(fitRange([...[...result.sums.values()].flat(), ...bound], [0, 1], 0.04, { nice: false }))
  const buildRegret = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = POLICIES.map((p) => ({
        name: p.label,
        x: result.ts,
        y: result.sums.get(p.id) ?? [],
        colour: slotColour(t, p.slot),
        width: 2,
      }))
      curves.push({
        name: 'EXP3 bound $\\sqrt{2TK \\ln K}$',
        x: result.ts,
        y: bound,
        colour: t.fg,
        dash: 'dashed',
        width: 2,
      })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'round $t$', limits: [0, HORIZON] },
        y: { label: 'regret vs best fixed arm', limits: regretY },
      })
    },
    [result, bound, regretY, t],
  )
  const buildProbs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            ARM_SLOTS.map((slot, i) => ({
              name: `$P$(arm ${i + 1})`,
              x: result.ts,
              y: result.probs.map((p) => p[i]),
              colour: slotColour(t, slot),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [0, HORIZON] },
          y: { label: 'EXP3 probability', limits: [0, 1] },
        },
      ),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EXP3 against a fixed sequence of rewards"
      caption="Three arms whose 0/1 rewards for every round are fixed in advance. Left: regret against the best single arm in hindsight, averaged over seeded runs. The first sequence is built by simulating UCB1: each round the arm UCB1 is about to pull pays 0 and the others pay 1. UCB1 is deterministic, so it earns nothing, and its regret grows linearly. EXP3 randomises and, on the same sequence, stays under its dashed $\sqrt{2TK \ln K}$ guarantee, with $T$ rounds and $K$ arms. On stochastic rewards EXP3 is worse than UCB1 and Thompson sampling, which exploit the stochastic structure. Right: EXP3's arm probabilities in one run. Too large a learning rate $\eta$ commits early and reacts to noise; too small a rate learns slowly."
      controls={
        <>
          <Select label="rewards" value={scenario} options={SCENARIOS} onChange={(v) => set({ scenario: v })} />
          <NumberField
            label="learning rate $\eta$ (× tuned value)"
            value={values.etaScale}
            onChange={(v) => set({ etaScale: v })}
            min={0.01}
            max={100}
            log
            ladder={[0.1, 0.3, 1, 3, 10]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        ...POLICIES.map((p) => ({
          label: `${p.label}: regret`,
          value: formatNumber(result.sums.get(p.id)?.at(-1) ?? NaN),
        })),
        { label: '$\\eta$', value: formatNumber(eta) },
        { label: 'bound $\\sqrt{2TK \\ln K}$', value: formatNumber(Math.sqrt(2 * HORIZON * K * Math.log(K))) },
      ]}
    >
      {/* min-w-0: a chart's fixed-width canvas would otherwise set its column's minimum and push the grid past the frame. */}
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart className="min-w-0" aspect={430 / 280} build={buildRegret} />
        <ResponsiveChart className="min-w-0" aspect={290 / 280} build={buildProbs} />
      </div>
    </FigureFrame>
  )
}
