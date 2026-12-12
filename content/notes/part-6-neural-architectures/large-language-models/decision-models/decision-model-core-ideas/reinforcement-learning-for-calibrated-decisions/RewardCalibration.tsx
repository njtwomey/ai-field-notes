import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const sigmoid = (u: number) => 1 / (1 + Math.exp(-u))
/** The true probability that the answer is "yes" in context x. */
const truth = (x: number) => sigmoid(1.5 * x)

const N = 500
const BATCH = 32
const GROUP = 4
const GRID = Array.from({ length: 121 }, (_, i) => -3 + i * 0.05)
const TRUE_CURVE = GRID.map(truth)

type Reward = 'correct' | 'coupled' | 'proper' | 'supervised'

/** Where each reward's expected value is maximised, as a function of the true probability p (see the note). */
const OPTIMUM: Record<Reward, (p: number) => number> = {
  correct: (p) => (p > 0.5 ? 1 : 0),
  coupled: (p) => Math.min(1, Math.max(0, 2 * p - 0.5)),
  proper: (p) => p,
  supervised: (p) => p,
}

/**
 * Policy-gradient training of a one-token yes/no decision π(yes | x) = σ(w x + b). Each step draws a batch of
 * contexts, samples a group of answers per context, scores each answer against the stored label, and moves (w, b)
 * along the score-function gradient with a leave-one-out group baseline, plus the exact gradient of any term that
 * depends on π directly. "supervised" is log-loss training on the label, for reference.
 */
function train(reward: Reward, lr: number, steps: number, seed: number): Float64Array {
  const r = new Generator(keyFromPath(0, seed))
  const xs = Array.from({ length: N }, () => -3 + 6 * item(r.uniform([])))
  const ys = xs.map((x) => (item(r.uniform([])) < truth(x) ? 1 : 0))
  const trace = new Float64Array(2 * (steps + 1))
  let w = 0
  let b = 0
  for (let s = 0; s <= steps; s++) {
    trace[2 * s] = w
    trace[2 * s + 1] = b
    if (s === steps) break
    let gw = 0
    let gb = 0
    for (let i = 0; i < BATCH; i++) {
      const n = Math.floor(item(r.uniform([])) * N)
      const x = xs[n]
      const y = ys[n]
      const pi = sigmoid(w * x + b)
      const dpi = pi * (1 - pi) // dπ/du
      let gu = 0 // d(objective)/du for this context
      if (reward === 'supervised') {
        gu = y - pi
      } else {
        const acts: number[] = []
        const rews: number[] = []
        for (let g = 0; g < GROUP; g++) {
          const a = item(r.uniform([])) < pi ? 1 : 0
          const c = a === y ? 1 : 0
          const pa = a === 1 ? pi : 1 - pi
          acts.push(a)
          rews.push(
            reward === 'correct' ? c : reward === 'coupled' ? c - (pa - c) ** 2 : 2 * c - pi * pi - (1 - pi) ** 2,
          )
          // Pathwise part: the coupled reward depends on π_a itself.
          if (reward === 'coupled') gu += (-2 * (pa - c) * (a === 1 ? dpi : -dpi)) / GROUP
        }
        const total = rews.reduce((t, v) => t + v, 0)
        for (let g = 0; g < GROUP; g++) {
          const adv = rews[g] - (total - rews[g]) / (GROUP - 1)
          gu += (adv * (acts[g] - pi)) / GROUP // ∂ log π(a) / ∂u = a − π
        }
        // The sharpness penalty −‖π‖² is a known function of π: its gradient is exact.
        if (reward === 'proper') gu += -2 * (2 * pi - 1) * dpi
      }
      gw += gu * x
      gb += gu
    }
    w += (lr * gw) / BATCH
    b += (lr * gb) / BATCH
  }
  return trace
}

const REWARDS: { value: Reward; label: string }[] = [
  { value: 'correct', label: 'correct answer: 1, else 0' },
  { value: 'coupled', label: 'correct − (π(a) − correct)²' },
  { value: 'proper', label: '2 × correct − ‖π‖²' },
  { value: 'supervised', label: 'supervised log loss' },
]

export function RewardCalibration() {
  const t = useTokens()
  const { values: state, set } = useParams({ reward: 'correct' as Reward, steps: 600, lr: 1, seed: 1 })
  const reward = state.reward
  const trace = useMemo(
    () => train(reward, state.lr, state.steps, state.seed),
    [reward, state.lr, state.steps, state.seed],
  )

  // The walk-through opens at step 0 for every new training run.
  const playback = usePlayback(state.steps + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const step = Math.min(playback.frame, state.steps)
  const w = trace[2 * step]
  const b = trace[2 * step + 1]

  const policy = useMemo(() => GRID.map((x) => sigmoid(w * x + b)), [w, b])
  const optimum = useMemo(() => TRUE_CURVE.map(OPTIMUM[reward]), [reward])
  let acc = 0
  let brier = 0
  let gap = 0
  for (let i = 0; i < GRID.length; i++) {
    const p = TRUE_CURVE[i]
    const q = policy[i]
    acc += q > 0.5 ? p : 1 - p
    brier += p * (1 - q) ** 2 + (1 - p) * q ** 2
    gap += Math.abs(q - p)
  }
  const m = GRID.length

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true probability p', x: GRID, y: TRUE_CURVE, colour: t.muted, width: 2 },
            { name: "the reward's optimum", x: GRID, y: optimum, colour: t.tab1, width: 2 },
            { name: 'model π', x: GRID, y: policy, colour: t.tab0, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'context x', limits: [-3, 3] },
          y: { label: 'probability of "yes"', limits: [0, 1] },
        },
      ),
    [optimum, policy, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which rewards keep a decision calibrated"
      playback={playback}
      caption="A yes-or-no decision model π(yes | x) = σ(wx + b), trained by policy gradient. In each context it samples four answers, a checker says which are correct, and each answer's reward is compared with the others' (a group baseline). The muted curve is the true probability, 'the reward's optimum' is where the chosen reward's expected value peaks, and 'model π' is the model at the current step. The correctness reward alone pushes towards certainty. Adding the squared error of the model's own probability for the sampled answer still overshoots. Doubling the correctness reward and subtracting the sum of squared probabilities is the Brier score in expectation, and stays calibrated, as supervised log loss does."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="reward" value={state.reward} options={REWARDS} onChange={(r) => set({ reward: r })} />
            <NumberField
              label="training steps"
              value={state.steps}
              onChange={(steps) => set({ steps })}
              min={10}
              max={5000}
              integer
              ladder={[200, 600, 2000]}
              slider={false}
            />
            <NumberField
              label="learning rate"
              value={state.lr}
              onChange={(lr) => set({ lr })}
              min={0.05}
              max={5}
              step={0.05}
              ladder={[0.3, 1, 3]}
              slider={false}
            />
            <NumberField
              label="seed"
              value={state.seed}
              onChange={(seed) => set({ seed })}
              min={1}
              max={999}
              integer
              slider={false}
            />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k} of ${state.steps}`} />
        </div>
      }
      readouts={[
        { label: 'slope w', value: formatNumber(w) },
        { label: 'accuracy', value: formatNumber(acc / m) },
        { label: 'expected Brier', value: formatNumber(brier / m) },
        { label: 'mean |π − p|', value: formatNumber(gap / m) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
