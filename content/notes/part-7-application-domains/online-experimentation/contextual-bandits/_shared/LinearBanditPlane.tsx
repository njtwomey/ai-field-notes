import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import {
  HORIZON,
  dot,
  ellipse,
  estimate,
  inverse,
  play,
  width,
  type ArmMode,
  type LinearPolicy,
  type Vec,
} from './linear'

/** A seeded random source in the shape `play` takes. */
const rng = (seed: number) => {
  const g = new Generator(keyFromPath(0, seed))
  return { uniform: () => item(g.uniform([])), normal: () => item(g.normal([])) }
}

const RUNS = 12
const RANGE: [number, number] = [-1.6, 1.6]
const MODES: { value: ArmMode; label: string }[] = [
  { value: 'fixed', label: 'fixed' },
  { value: 'context', label: 'new each round' },
]
const POLICIES: { id: LinearPolicy; label: string; slot: number }[] = [
  { id: 'linucb', label: 'LinUCB', slot: 0 },
  { id: 'lints', label: 'linear Thompson sampling', slot: 1 },
  { id: 'greedy', label: 'greedy ridge', slot: 3 },
]

/** Mean cumulative regret of every policy over RUNS seeds. Plain values in, so the memo is exact. */
function averageRegret(t0: number, t1: number, mode: ArmMode, lambda: number, alpha: number, v: number, seed: number) {
  const settings = { mode, lambda, alpha, v }
  return new Map(
    POLICIES.map((p) => {
      const sum = new Array<number>(HORIZON).fill(0)
      for (let run = 0; run < RUNS; run++) {
        play(p.id, [t0, t1], settings, seed * 100 + run, rng, false).regret.forEach((r, i) => (sum[i] += r / RUNS))
      }
      return [p.id, sum] as const
    }),
  )
}

/**
 * A two-dimensional linear bandit seen in parameter space: the true θ* (draggable), the ridge estimate, the confidence
 * ellipse (LinUCB) or posterior ellipse (linear Thompson sampling), the arms of the current round as arrows, and the
 * regret of LinUCB, linear Thompson sampling and greedy ridge regression averaged over seeded runs.
 */
export function LinearBanditPlane({ policy }: { policy: 'linucb' | 'lints' }) {
  const [theta, setTheta] = useState<Vec>([-0.25, 0.7])
  const tk = useTokens()
  const { values: state, set } = useParams({ lambda: 1, mode: 'fixed' as ArmMode, seed: 1, alpha: 1, v: 0.3 })
  const playback = usePlayback(HORIZON, { fps: 60 })
  const { seek } = playback
  const round = Math.min(playback.frame, HORIZON - 1)

  const [t0, t1] = theta
  const run = useMemo(
    () =>
      play(
        policy,
        [t0, t1],
        { mode: state.mode, lambda: state.lambda, alpha: state.alpha, v: state.v },
        state.seed * 100,
        rng,
        true,
      ),
    [policy, t0, t1, state.mode, state.lambda, state.alpha, state.v, state.seed],
  )
  const regret = useMemo(
    () => averageRegret(t0, t1, state.mode, state.lambda, state.alpha, state.v, state.seed),
    [t0, t1, state.mode, state.lambda, state.alpha, state.v, state.seed],
  )

  const current = run.rounds[round]
  const s = current.stats
  const hat = estimate(s)
  const x = current.arms[current.chosen]
  const radius = policy === 'linucb' ? state.alpha : state.v
  const ring = ellipse(s, hat, Math.max(radius, 1e-6))
  const slot = policy === 'linucb' ? 0 : 1
  const values = current.arms.map((a) => dot(a, theta))
  const bestArm = values.indexOf(Math.max(...values))

  // LinUCB's optimistic parameter for the chosen arm: the point of the ellipse furthest along x, θ̂ + α V⁻¹x / ‖x‖.
  const [a, c, d] = inverse(s)
  const w = width(s, x)
  const optimistic: Vec = [
    hat[0] + (state.alpha * (a * x[0] + c * x[1])) / w,
    hat[1] + (state.alpha * (c * x[0] + d * x[1])) / w,
  ]

  const drawn = current.draw
  const buildPlane = useCallback(
    (fig: Figure) => {
      const slotColour = (k: number) => [tk.tab0, tk.tab1, tk.tab2, tk.tab3, tk.tab4][k] ?? tk.fg
      const colour = slotColour(slot)
      const outer = policy === 'lints' ? ellipse(s, hat, 2 * Math.max(radius, 1e-6)) : []
      const marked = policy === 'linucb' ? optimistic : drawn
      return cartesian(
        [
          lines([
            {
              name:
                policy === 'linucb'
                  ? 'confidence ellipse $\\|\\theta - \\hat{\\theta}\\|_V = \\alpha$'
                  : 'posterior ellipse, one standard deviation',
              x: ring.map((p) => p[0]),
              y: ring.map((p) => p[1]),
              colour,
              width: 2,
            },
            ...(policy === 'lints'
              ? [
                  {
                    name: 'two standard deviations',
                    x: outer.map((p) => p[0]),
                    y: outer.map((p) => p[1]),
                    colour,
                    width: 2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'pulled arm', x: [0, x[0]], y: [0, x[1]], colour: slotColour(4), width: 2 },
          ]),
          vectorField(
            current.arms.map((arm) => ({ from: [0, 0] as [number, number], to: arm, magnitude: 1 })),
            { colour: tk.fg, head: 8, width: 1.5 },
          ),
          points([
            // Grey, apart from the ellipses' colour, which the legend would otherwise give to two kinds of mark.
            { name: 'ridge estimate $\\hat{\\theta}$', x: [hat[0]], y: [hat[1]], colour: tk.muted, size: 9 },
            ...(marked
              ? [
                  {
                    name:
                      policy === 'linucb'
                        ? 'optimistic $\\theta$ for the pulled arm'
                        : 'posterior draw $\\tilde{\\theta}$',
                    x: [marked[0]],
                    y: [marked[1]],
                    colour: slotColour(2),
                  },
                ]
              : []),
            {
              name: 'true $\\theta^*$ (drag)',
              x: [theta[0]],
              y: [theta[1]],
              colour: tk.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\theta_1$', limits: RANGE },
          y: { label: '$\\theta_2$', limits: RANGE },
        },
      )
    },
    [policy, s, hat, radius, ring, x, current.arms, optimistic, drawn, theta, slot, tk],
  )

  const ts = useMemo(() => Array.from({ length: HORIZON }, (_, i) => i + 1), [])
  const regretTop = useHeldRange([0, Math.max(1e-9, ...POLICIES.flatMap((p) => regret.get(p.id) ?? []))])
  const buildRegret = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            POLICIES.map((p) => ({
              name: p.label,
              x: ts,
              y: regret.get(p.id) ?? [],
              colour: [tk.tab0, tk.tab1, tk.tab2, tk.tab3][p.slot] ?? tk.fg,
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [0, HORIZON] },
          y: { label: 'cumulative regret', limits: [0, regretTop[1]] },
        },
      ),
    [ts, regret, regretTop, tk],
  )

  const scores =
    policy === 'linucb'
      ? current.arms.map((arm) => `${formatNumber(dot(arm, hat))} + ${formatNumber(state.alpha * width(s, arm))}`)
      : current.arms.map((arm) => formatNumber(dot(arm, current.draw!)))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title={policy === 'linucb' ? 'LinUCB in parameter space' : 'Linear Thompson sampling in parameter space'}
      caption={
        policy === 'linucb'
          ? 'Five arms (arrows) with rewards $\\mathbf{x}^\\top \\theta^*$ plus Gaussian noise; drag the true $\\theta^*$ (the dark green handle on the ink diamond). The ellipse is the confidence set around the ridge estimate $\\hat{\\theta}$. Each arm’s index is its score at the point of the ellipse furthest in its direction, $\\mathbf{x}^\\top \\hat{\\theta} + \\alpha \\|\\mathbf{x}\\|_{V^{-1}}$; the marked point is that point for the pulled arm. The ellipse shrinks fastest along the directions of pulled arms. With fixed arms, greedy ridge regression ($\\alpha = 0$) often settles on a wrong arm; LinUCB keeps the other directions open until they are ruled out. With arms that change every round, the arms’ own variety explores, and greedy does nearly as well. Right: regret averaged over seeded runs; play the rounds or drag the dark green guide through them.'
          : 'Five arms (arrows) with rewards $\\mathbf{x}^\\top \\theta^*$ plus Gaussian noise; drag the true $\\theta^*$ (the dark green handle on the ink diamond). The ellipses are one and two standard deviations of the Gaussian posterior $\\mathcal{N}(\\hat{\\theta}, v^2 V^{-1})$. Each round draws one $\\tilde{\\theta}$ from it (the marked point) and pulls the arm with the largest $\\mathbf{x}^\\top \\tilde{\\theta}$. Early on the draws scatter widely and different arms win; as the posterior shrinks the draws cluster near $\\theta^*$ and the best arm wins nearly always. Right: regret averaged over seeded runs; play the rounds or drag the dark green guide through them.'
      }
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="ridge penalty $\lambda$"
              value={state.lambda}
              onChange={(v) => set({ lambda: v })}
              min={0.05}
              max={5}
              step={0.05}
            />
            <Select label="arms" value={state.mode} options={MODES} onChange={(v) => set({ mode: v })} />
            <NumberField
              label="seed"
              value={state.seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={30}
              step={1}
              integer
            />
            {policy === 'linucb' ? (
              <NumberField
                label="confidence radius $\alpha$"
                value={state.alpha}
                onChange={(v) => set({ alpha: v })}
                min={0}
                max={3}
                step={0.05}
              />
            ) : (
              <NumberField
                label="posterior scale $v$"
                value={state.v}
                onChange={(v) => set({ v })}
                min={0}
                max={1.5}
                step={0.05}
              />
            )}
          </div>
          <Player controller={playback} stamp={(r) => `round t = ${r}`} />
        </div>
      }
      readouts={[
        {
          label:
            policy === 'linucb'
              ? 'arm scores $\\mathbf{x}^\\top \\hat{\\theta}$ + bonus'
              : 'arm scores $\\mathbf{x}^\\top \\tilde{\\theta}$',
          value: scores.join(' | '),
        },
        {
          label: 'pulled arm',
          value: `${current.chosen + 1}${current.chosen === bestArm ? ' (best)' : ` (best is ${bestArm + 1})`}`,
        },
        { label: '$\\hat{\\theta}$', value: `(${formatNumber(hat[0])}, ${formatNumber(hat[1])})` },
        ...POLICIES.map((p) => ({
          label: `${p.label}: regret at T`,
          value: formatNumber(regret.get(p.id)?.at(-1) ?? NaN),
        })),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[theta]}
              labels={['θ*']}
              colour={tk.tab5}
              constrain={([px, py]) => {
                const n = Math.hypot(px, py)
                const scale = n > 1.2 ? 1.2 / n : 1
                return [Math.round(px * scale * 100) / 100, Math.round(py * scale * 100) / 100]
              }}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setTheta([p[0], p[1]])
              }}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildRegret}
          overlay={
            <DraggableLine
              colour={tk.tab5}
              axis="x"
              value={round}
              onChange={(r) => seek(Math.max(0, Math.min(HORIZON - 1, Math.round(r))))}
              min={0}
              max={HORIZON - 1}
              step={1}
              label="round"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
