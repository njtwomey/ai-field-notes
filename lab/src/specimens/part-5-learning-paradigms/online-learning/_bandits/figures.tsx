/**
 * Bandit specimens on omai-engine's agents: the regret of six policies on Bernoulli arms against the Lai–Robbins
 * bound (`banditAlgorithm` per policy and replicate, common random numbers), and one UCB1 or Thompson run round by
 * round with the index or posterior draw behind every pull.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  banditAlgorithm,
  epsilonGreedyBandit,
  exp3,
  klUcb,
  randomAgent,
  thompsonBernoulli,
  ucb1,
  type BanditState,
} from 'omai-engine/agents'
import { bernoulliBandit } from 'omai-engine/environments'
import { foldIn, gammaVariates, keyFromPath, type Key } from 'omai-engine/random'
import { laiRobbinsBound, ucb1Index, type Agent } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'

type BanditEnv = ReturnType<typeof bernoulliBandit.create>
type ArmAgent = Agent<BanditState, unknown, number>

/** One policy's pulls on the bandit from a root key: yields the pulls made, returns the cumulative regret. */
function* pulls<G>(
  env: BanditEnv,
  agent: Agent<G, number, number>,
  root: Key,
  horizon: number,
): Generator<number, readonly number[]> {
  let regret: readonly number[] = []
  for (const s of iterate(banditAlgorithm(env, agent, { pulls: horizon, key: root }), { maxSteps: horizon })) {
    regret = s.state.regret
    if (s.state.t % 250 === 0) yield s.state.t
  }
  return regret
}

type Pulls = (env: BanditEnv, root: Key, horizon: number) => Generator<number, readonly number[]>
const POLICIES: { name: string; run: Pulls; slot: number }[] = [
  { name: 'uniform', run: (env, k, h) => pulls(env, randomAgent(env), k, h), slot: 7 },
  {
    name: 'ε-greedy (ε = 0.1)',
    run: (env, k, h) => pulls(env, epsilonGreedyBandit(env, { epsilon: 0.1 }), k, h),
    slot: 3,
  },
  { name: 'EXP3 (γ = 0.1)', run: (env, k, h) => pulls(env, exp3(env, { gamma: 0.1 }), k, h), slot: 4 },
  { name: 'UCB1', run: (env, k, h) => pulls(env, ucb1(env), k, h), slot: 0 },
  { name: 'KL-UCB', run: (env, k, h) => pulls(env, klUcb(env), k, h), slot: 2 },
  { name: 'Thompson sampling', run: (env, k, h) => pulls(env, thompsonBernoulli(env), k, h), slot: 1 },
]
const POINTS = 100

interface RegretCurves {
  readonly t: number[]
  /** Mean cumulative regret per policy at the rounds `t`. */
  readonly mean: number[][]
  readonly means: readonly number[]
}

/**
 * The mean cumulative pseudo-regret of every policy over replicates, with common random numbers (replicate k runs
 * every policy from the same root key), sampled at about 100 rounds. A generator, so the page paints between slices.
 */
function* regretCurves(means: readonly number[], horizon: number, replicates: number): Generator<number, RegretCurves> {
  const env = bernoulliBandit.create({ probs: [...means] })
  const root = keyFromPath(0, 'lab/bandits/regret')
  const t = Array.from(
    new Set(Array.from({ length: POINTS }, (_, i) => Math.max(1, Math.round(((i + 1) * horizon) / POINTS)))),
  )
  const sums = POLICIES.map(() => new Float64Array(t.length))
  const total = replicates * POLICIES.length
  let done = 0
  for (let r = 0; r < replicates; r++) {
    for (const [p, policy] of POLICIES.entries()) {
      const it = policy.run(env, foldIn(root, r), horizon)
      let next = it.next()
      while (!next.done) {
        yield (done + next.value / horizon) / total
        next = it.next()
      }
      const regret = next.value
      t.forEach((ti, j) => {
        sums[p][j] += regret[ti - 1] ?? 0
      })
      done++
    }
  }
  return { t, mean: sums.map((s) => Array.from(s, (v) => v / replicates)), means }
}

export function RegretSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ m1: 0.45, m2: 0.55, m3: 0.6, horizon: 1000, runs: 10 })
  const { m1, m2, m3, horizon, runs } = values
  const stages = useMemo(
    () => [{ name: 'rolling out', run: () => regretCurves([m1, m2, m3], horizon, runs) }],
    [m1, m2, m3, horizon, runs],
  )
  const job = useJob<RegretCurves>({ stages, inputs: [stages] })
  // Keep the last finished curves on screen (faded) while a new run computes.
  const [shown, setShown] = useState<RegretCurves | undefined>(undefined)
  if (job.phase === 'done' && job.result !== undefined && job.result !== shown) setShown(job.result)
  const running = job.phase === 'running'
  const final = shown ? shown.mean.map((m) => m[m.length - 1] ?? 0) : []
  const constant = shown ? laiRobbinsBound(shown.means, Math.E) : Number.NaN
  const build = useCallback(
    (fig: Figure) => {
      if (!shown)
        return cartesian([], {
          figure: fig,
          x: { label: 'round t', limits: [0, horizon] },
          y: { label: 'cumulative regret' },
        })
      const curves: Curve[] = POLICIES.map((p, i) => ({
        name: p.name,
        x: shown.t,
        y: shown.mean[i],
        colour: slot(tk, p.slot),
      }))
      curves.push({
        name: 'Lai–Robbins ln t',
        x: shown.t,
        y: shown.t.map((ti) => constant * Math.log(ti)),
        colour: tk.fg,
        dash: 'dashed',
      })
      const top = Math.max(...final.slice(1)) * 1.3 + 1
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'round t', limits: [0, shown.t[shown.t.length - 1] ?? horizon] },
        y: { label: 'cumulative regret', limits: [0, top] },
      })
    },
    [shown, final, constant, horizon, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Regret of bandit policies"
      purpose="Uniform play's regret grows linearly, ε-greedy's linearly but slower, and the index and sampling policies' logarithmically, near the Lai–Robbins lower bound (dashed)."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Bernoulli arms" columns={3}>
            <NumberField label="μ₁" value={m1} onChange={(v) => set({ m1: v })} min={0.05} max={0.95} step={0.01} />
            <NumberField label="μ₂" value={m2} onChange={(v) => set({ m2: v })} min={0.05} max={0.95} step={0.01} />
            <NumberField label="μ₃" value={m3} onChange={(v) => set({ m3: v })} min={0.05} max={0.95} step={0.01} />
          </ControlPanel>
          <ControlPanel title="2 · experiment" columns={2}>
            <NumberField
              label="horizon"
              value={horizon}
              onChange={(v) => set({ horizon: v })}
              min={1}
              max={10_000}
              integer
              ladder={[300, 1000, 3000, 10_000]}
            />
            <NumberField
              label="replicates"
              value={runs}
              onChange={(v) => set({ runs: v })}
              min={1}
              max={200}
              integer
              ladder={[5, 10, 20, 50]}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        ...POLICIES.map((p, i) => ({ label: p.name, value: final[i] === undefined ? '—' : final[i].toFixed(1) })),
        { label: 'Lai–Robbins constant', value: Number.isFinite(constant) ? constant.toFixed(2) : '—' },
        ...(running ? [{ label: 'computing', value: `${Math.round(job.progress * 100)} %` }] : []),
      ]}
      caption={`Cumulative pseudo-regret averaged over ${runs} replicates with common random numbers (omai banditAlgorithm: each policy is an Agent pulling the arms of bernoulliBandit, replicate k from foldIn(root, k) for every policy; regret from the environment's oracle), and laiRobbinsBound.`}
    >
      <div style={{ opacity: running ? 0.5 : 1, transition: 'opacity 150ms' }}>
        <ResponsiveChart aspect={720 / 360} narrowAspect={1.2} build={build} />
      </div>
    </FigureFrame>
  )
}

type StepPolicy = 'ucb1' | 'thompson'
const STEP_POLICIES: { value: StepPolicy; label: string }[] = [
  { value: 'ucb1', label: 'UCB1' },
  { value: 'thompson', label: 'Thompson sampling' },
]
const STEP_MEANS = [0.3, 0.5, 0.6]
const ROUNDS = 300
const ARM_NAMES = ['arm 1', 'arm 2', 'arm 3']

interface StepState {
  readonly agent: BanditState & { readonly alpha?: Float64Array; readonly beta?: Float64Array }
  readonly t: number
  readonly last: number | undefined
  readonly regret: number
}

export function UcbStepsSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ policy: 'ucb1' as StepPolicy })
  const policyId = values.policy
  const root = useMemo(() => keyFromPath(0, 'lab/bandits/ucb-steps'), [])
  const run = useMemo(() => {
    const env = bernoulliBandit.create({ probs: STEP_MEANS })
    const agent: ArmAgent = policyId === 'ucb1' ? ucb1(env) : thompsonBernoulli(env)
    // The histories grow in place: keep each state's own numbers.
    return Array.from(
      iterate(banditAlgorithm(env, agent, { pulls: ROUNDS, key: root }), { maxSteps: ROUNDS }),
      (s): StepState => ({
        agent: s.state.agent,
        t: s.state.t,
        last: s.state.actions[s.state.t - 1],
        regret: s.state.regret[s.state.t - 1] ?? 0,
      }),
    )
  }, [policyId, root])
  const pb = usePlayback(run.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const step = Math.min(pb.frame, run.length - 1)
  const s = run[step]
  const counts = Array.from(s.agent.counts)
  const empirical = Array.from(s.agent.means)
  // The scores behind the last pull, from the agent as it was before it: the UCB1 index (c = 2), or Thompson's
  // posterior draw, regenerated from the key banditAlgorithm gave that pull's act.
  const scores = useMemo(() => {
    if (step === 0) return [0, 0, 0]
    const prev = run[step - 1].agent
    if (policyId === 'ucb1') return [0, 1, 2].map((a) => ucb1Index(prev.means[a], prev.counts[a], prev.t, 2))
    const alpha = Array.from(prev.alpha ?? []),
      beta = Array.from(prev.beta ?? [])
    const g = gammaVariates(foldIn(foldIn(foldIn(root, 2), step - 1), 0), [...alpha, ...beta])
    return [0, 1, 2].map((a) => (g[a] ?? 0) / ((g[a] ?? 0) + (g[3 + a] ?? 0)))
  }, [run, step, policyId, root]).map((v) => (Number.isFinite(v) ? v : 1.5))
  const regret = useMemo(() => ({ x: run.map((r) => r.t), y: run.map((r) => r.regret) }), [run])
  const regretTop = Math.max(1, ...regret.y) * 1.05
  const buildArms = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram([0, 1, 2], {
            name: policyId === 'ucb1' ? 'UCB index' : 'posterior draw',
            bins: [0, 1, 2].flatMap((k) => [k - 0.3, k + 0.3]),
            weights: scores,
            colour: slot(tk, 0),
            opacity: 0.85,
          }),
          points([
            { name: 'empirical mean', x: [0, 1, 2], y: empirical, colour: tk.fg, symbol: 'diamond', size: 12 },
            { name: 'true mean', x: [0, 1, 2], y: STEP_MEANS, colour: slot(tk, 1), size: 9 },
          ]),
        ],
        {
          figure: fig,
          x: {
            label: 'arm',
            limits: [-0.5, 2.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (ARM_NAMES[v] ?? '') : ''),
          },
          y: { label: 'value', limits: [0, 1.6] },
        },
      ),
    [scores, empirical, policyId, tk],
  )
  const buildRegret = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'cumulative regret', x: regret.x, y: regret.y, colour: slot(tk, 2) }])], {
        figure: fig,
        legend: false,
        x: { label: 'round', limits: [0, ROUNDS] },
        y: { label: 'regret', limits: [0, regretTop] },
      }),
    [regret, regretTop, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One run, round by round"
      purpose="UCB1 pulls the arm with the largest optimistic index; an arm's bonus shrinks as it is pulled, so a poor arm is pulled only often enough to rule it out. Thompson sampling pulls the arm whose posterior draw is largest."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <Choice label="policy" value={policyId} options={STEP_POLICIES} onChange={(p) => set({ policy: p })} />
          <Player controller={pb} stamp={(f) => `round ${Math.min(f, run.length - 1)} of ${run.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'pulls', value: counts.join(' / ') },
        { label: 'last arm', value: s.last === undefined ? '—' : String(s.last + 1) },
        { label: 'cumulative regret', value: s.regret.toFixed(2) },
      ]}
      caption="Drag the round line on the regret curve or play. omai banditAlgorithm of the policy (an Agent) on bernoulliBandit, 300 rounds on Bernoulli arms with means 0.3, 0.5 and 0.6; an unpulled arm's index is infinite (drawn at 1.5)."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 280} build={buildArms} />
        <ResponsiveChart
          aspect={360 / 280}
          build={buildRegret}
          overlay={
            <DraggableLine
              axis="x"
              value={step}
              onChange={(v) => seek(Math.max(0, Math.min(run.length - 1, Math.round(v))))}
              min={0}
              max={run.length - 1}
              step={1}
              label="round"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
