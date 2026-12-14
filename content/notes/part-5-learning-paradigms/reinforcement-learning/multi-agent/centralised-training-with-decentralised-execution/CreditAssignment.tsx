import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gradientSamples, gradientVariance, type Signal, trueGradient } from '../_shared/credit-assignment'

const SIGNALS: { key: Signal; label: string }[] = [
  { key: 'reward', label: 'team reward' },
  { key: 'baseline', label: 'reward minus its mean' },
  { key: 'counterfactual', label: 'counterfactual advantage' },
]
const DRAWS = 300
const MAX_AGENTS = 50
const AGENTS = Array.from({ length: MAX_AGENTS }, (_, i) => i + 1)
/** A fixed low-discrepancy vertical spread for the strip plot (not random: the same for every draw set). */
const JITTER = Array.from({ length: DRAWS }, (_, k) => (((k * 0.6180339887) % 1) - 0.5) * 0.55)
const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/**
 * Agent 1's batch policy-gradient estimate in a team game where the shared reward counts the agents that choose
 * action 1 (`../_shared/credit-assignment`, seeded omai Generator draws): the spread of the estimate under the team
 * reward, a mean baseline and the counterfactual advantage of a centralised critic, and its exact standard deviation
 * against the number of agents.
 */
export function CreditAssignment() {
  const t = useTokens()
  const { values, set } = useParams({ agents: 8, p: 0.5, noise: 1, batch: 8, seed: 1 })
  const { agents, p, noise, batch, seed } = values
  const colour = useMemo<Record<Signal, string>>(
    () => ({ reward: t.tab0, baseline: t.tab1, counterfactual: t.tab2 }),
    [t],
  )
  const samples = useMemo(
    () => gradientSamples({ agents, p, noise, batch, draws: DRAWS, seed }),
    [agents, p, noise, batch, seed],
  )
  const exact = useMemo(() => gradientVariance(agents, p, noise, batch), [agents, p, noise, batch])
  const curves = useMemo(() => AGENTS.map((n) => gradientVariance(n, p, noise, batch)), [p, noise, batch])
  const g = trueGradient(p)

  const buildStrip = useCallback(
    (fig: Figure) => {
      const all = SIGNALS.flatMap((s) => samples[s.key])
      const lo = Math.min(g - 0.05, ...all)
      const hi = Math.max(g + 0.05, ...all)
      return cartesian(
        [
          points(
            SIGNALS.map((s, row) => ({
              name: s.label,
              x: samples[s.key],
              y: samples[s.key].map((_, k) => row + (JITTER[k] ?? 0)),
              colour: colour[s.key],
              size: 3,
              opacity: 0.5,
            })),
          ),
          lines([{ name: 'true gradient', x: [g, g], y: [-0.6, 2.6], colour: t.fg, width: 1.5, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          legend: false,
          title: `${DRAWS} batch estimates of agent 1's gradient`,
          x: { label: 'estimate of $\\partial J / \\partial \\theta_1$', limits: [lo, hi] },
          y: {
            limits: [-0.6, 2.6],
            ticks: { interval: 1 },
            format: (v: number) => SIGNALS[Math.round(v)]?.label ?? '',
            splitLine: false,
          },
        },
      )
    },
    [samples, g, colour, t],
  )

  const buildSpread = useCallback(
    (fig: Figure) => {
      const sd = (s: Signal) => curves.map((c) => Math.sqrt(c[s]))
      return cartesian(
        [
          lines(SIGNALS.map((s) => ({ name: s.label, x: AGENTS, y: sd(s.key), colour: colour[s.key], width: 2 }))),
          lines([{ name: 'true gradient', x: [1, MAX_AGENTS], y: [g, g], colour: t.fg, width: 1, dash: 'dashed' }]),
          points([
            {
              name: 'chosen number of agents',
              x: SIGNALS.map(() => agents),
              y: SIGNALS.map((s) => Math.sqrt(exact[s.key])),
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'standard deviation of the estimate',
          x: { label: 'number of agents $n$', limits: [1, MAX_AGENTS] },
          y: { label: 'standard deviation', limits: [0, 1.05 * Math.max(g, ...sd('reward'))] },
        },
      )
    },
    [curves, colour, agents, exact, g, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Credit assignment with a shared reward"
      caption={`$n$ agents each choose action 1 with probability $p$ and share one reward: the number of agents that chose 1, plus Gaussian noise of standard deviation $\\sigma$. Agent 1's true policy gradient (dashed) is $p(1 - p)$. Each estimate averages a batch of $B$ joint actions, weighting agent 1's score $a_1 - p$ by one of three signals: the team reward, the team reward minus its mean (a baseline an independent learner can learn), or the counterfactual advantage of a centralised critic, which compares the joint action with agent 1's alternatives while the others' actions stay fixed. Left: ${DRAWS} seeded batch estimates per signal. Right: the exact standard deviation of the estimate against the number of agents; the other agents' actions add variance to the first two signals and none to the counterfactual one. At $p = 1/2$ the counterfactual estimate equals the true gradient in every batch. Drag the vertical line on the right to change $n$.`}
      controls={
        <>
          <NumberField
            label="agents $n$"
            value={agents}
            onChange={(v) => set({ agents: v })}
            min={1}
            max={MAX_AGENTS}
            step={1}
            integer
            ladder={[2, 8, 32]}
          />
          <NumberField
            label="probability $p$ of action 1"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="reward noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={5}
            step={0.1}
          />
          <NumberField
            label="batch size $B$"
            value={batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={512}
            step={1}
            integer
            ladder={[1, 8, 64]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'true gradient', value: fmt(g) },
        ...SIGNALS.map((s) => ({ label: `sd: ${s.label}`, value: fmt(Math.sqrt(exact[s.key])) })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildStrip} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.3}
          build={buildSpread}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={agents}
              onChange={(v) => set({ agents: Math.round(v) })}
              min={1}
              max={MAX_AGENTS}
              step={1}
              label="number of agents"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
