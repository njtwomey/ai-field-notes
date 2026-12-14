import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { slotColour } from '../../_shared/figure-helpers'

const START_MEANS = [0.7, 0.6, 0.5, 0.4, 0.3]
const MAX_ROUNDS = 20000
const POINTS = 300

/** Hoeffding radius after s samples per arm, with the union bound over K arms and all rounds. */
const radius = (s: number, k: number, delta: number) => Math.sqrt(Math.log((4 * k * s * s) / delta) / (2 * s))

type Run = {
  /** Recorded rounds and, per arm, lower and upper bounds (NaN once eliminated). */
  rounds: number[]
  lower: number[][]
  upper: number[][]
  /** Round at which each arm was eliminated (the survivor: the stopping round). */
  eliminated: number[]
  winner: number
  stop: number
  /** Round at which uniform sampling with the same intervals would separate the leader from every other arm. */
  uniformStop: number
}

/**
 * Successive elimination on Bernoulli arms. Arm i's s-th reward is the s-th draw of its own seeded stream, so uniform
 * sampling, run on the same streams, sees exactly the same data for the arms both algorithms sample.
 */
function run(means: number[], delta: number, seed: number): Run {
  const k = means.length
  const streams = means.map((_, i) => new Generator(keyFromPath(0, seed * 1000 + i)))
  const sums = new Array<number>(k).fill(0)
  const active = means.map(() => true)
  const eliminated = new Array<number>(k).fill(0)
  const lower: number[][] = means.map(() => [])
  const upper: number[][] = means.map(() => [])
  const rounds: number[] = []
  let stop = 0
  let uniformStop = 0
  for (let s = 1; s <= MAX_ROUNDS; s++) {
    // Uniform sampling keeps drawing every arm, so all sums advance; elimination simply stops looking at dead arms.
    for (let i = 0; i < k; i++) sums[i] += item(streams[i].uniform([])) < means[i] ? 1 : 0
    const r = radius(s, k, delta)
    const hat = sums.map((v) => v / s)
    if (!uniformStop) {
      const lead = hat.indexOf(Math.max(...hat))
      if (hat.every((h, i) => i === lead || h + r < hat[lead] - r)) uniformStop = s
    }
    if (!stop) {
      const bestLower = Math.max(...hat.map((h, i) => (active[i] ? h - r : -Infinity)))
      for (let i = 0; i < k; i++) {
        if (active[i] && hat[i] + r < bestLower) {
          active[i] = false
          eliminated[i] = s
        }
      }
      rounds.push(s)
      for (let i = 0; i < k; i++) {
        lower[i].push(active[i] || eliminated[i] === s ? hat[i] - r : NaN)
        upper[i].push(active[i] || eliminated[i] === s ? hat[i] + r : NaN)
      }
      if (active.filter(Boolean).length === 1) stop = s
    }
    if (stop && uniformStop) break
  }
  if (!stop) stop = MAX_ROUNDS
  // Arms still active at the stop (one, or several if the cap was hit) were sampled in every round.
  active.forEach((on, i) => {
    if (on) eliminated[i] = stop
  })
  const winner = active.indexOf(true)
  // Thin the record to about POINTS rounds for drawing.
  const step = Math.max(1, Math.ceil(rounds.length / POINTS))
  const keep = rounds.map((_, j) => j).filter((j) => j % step === 0 || j === rounds.length - 1)
  return {
    rounds: keep.map((j) => rounds[j]),
    lower: lower.map((l) => keep.map((j) => l[j])),
    upper: upper.map((u) => keep.map((j) => u[j])),
    eliminated,
    winner,
    stop,
    uniformStop: uniformStop || MAX_ROUNDS,
  }
}

/** Successive elimination round by round, with draggable arm means, against uniform sampling on the same data. */
export function SuccessiveElimination() {
  const t = useTokens()
  const [means, setMeans] = useState(START_MEANS)
  const { values, set } = useParams({ delta: 0.05, seed: 1 })
  const { delta, seed } = values

  const meansKey = means.join(',')
  const result = useMemo(() => run(meansKey.split(',').map(Number), delta, seed), [meansKey, delta, seed])
  const k = means.length
  const best = Math.max(...means)
  const sorted = [...means].sort((a, b) => b - a)
  const gaps = means.map((m) => (m === best ? best - sorted[1] : best - m))
  const complexity = gaps.reduce((acc, g) => acc + 1 / Math.max(g, 1e-3) ** 2, 0)
  const samples = result.eliminated.reduce((a, b) => a + b, 0)
  const correct = means[result.winner] === best

  // Rounds start at 0: only the far end is fitted (padding both ends put the axis start at −2000).
  const boundsX = useHeldRange([0, fitRange(result.rounds, [0, 1], 0.04)[1]])
  const buildBounds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Each arm's upper and lower bound as one curve with a break, so the legend lists the arm once.
          lines(
            means.map((_, i) => ({
              name: `arm ${i + 1}`,
              x: [...result.rounds, NaN, ...result.rounds],
              y: [...result.upper[i], NaN, ...result.lower[i]],
              colour: slotColour(t, i),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'round $s$ (samples per surviving arm)', limits: boundsX },
          y: { label: 'confidence bounds', limits: [0, 1] },
        },
      ),
    [means, result, boundsX, t],
  )

  const buildArms = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              x: means.map((_, i) => i + 1),
              height: result.eliminated.map((e) => e / samples),
              width: 0.6,
              name: 'samples (share of total)',
              colour: t.muted,
              opacity: 0.75,
            },
          ]),
          points([
            {
              name: 'true mean (drag)',
              x: means.map((_, i) => i + 1),
              y: means,
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'arm', limits: [0.5, k + 0.5], ticks: { interval: 1 } },
          y: { label: 'mean / share', limits: [0, 1] },
        },
      ),
    [result.eliminated, samples, means, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Successive elimination"
      caption="Five Bernoulli arms whose true means are draggable dark green handles on the right. In each round every surviving arm is sampled once, and each gets a Hoeffding interval whose width shrinks like $\sqrt{\log(s^2/\delta)/s}$ after $s$ samples, with $\delta$ the error probability. An arm is dropped when its upper bound falls below the highest lower bound. Arms far from the best go early; the runner-up survives longest, and its gap sets the total cost. The bars show where the samples went. Uniform sampling on the same data needs every arm to be sampled until the closest pair separates."
      controls={
        <>
          <NumberField
            label="error probability $\delta$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.001}
            max={0.5}
            step={0.001}
            format={(v) => formatNumber(v)}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={40}
            step={1}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'recommended arm', value: `arm ${result.winner + 1} (${correct ? 'correct' : 'wrong'})` },
        { label: 'samples, successive elimination', value: samples.toLocaleString() },
        { label: 'samples, uniform with the same intervals', value: (k * result.uniformStop).toLocaleString() },
        { label: 'elimination rounds', value: result.eliminated.map((e, i) => `${i + 1}: ${e}`).join(', ') },
        { label: 'complexity $H = \\sum_i 1/\\Delta_i^2$', value: formatNumber(complexity) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
        <ResponsiveChart className="min-w-0" aspect={480 / 280} build={buildBounds} />
        <ResponsiveChart
          className="min-w-0"
          aspect={240 / 280}
          build={buildArms}
          overlay={
            <DraggablePoints
              points={means.map((m, i): [number, number] => [i + 1, m])}
              constrainEach={(i) => chain(alongAxis('y', i + 1), inBox([i + 1, i + 1], [0.05, 0.95]))}
              colour={t.tab5}
              labels={means.map((_, i) => `arm ${i + 1}`)}
              onChange={(pts) =>
                setMeans((prev) =>
                  prev.map((v, j) => {
                    const p = pts[j]
                    return p ? Math.min(0.95, Math.max(0.05, Math.round(p[1] * 100) / 100)) : v
                  }),
                )
              }
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
