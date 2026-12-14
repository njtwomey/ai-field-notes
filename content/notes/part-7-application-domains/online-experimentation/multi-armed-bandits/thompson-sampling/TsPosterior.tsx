import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { sampleBeta } from '../_shared/bandits'
import { seededRand } from '../_shared/rand'
import { beta } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'
import { slotColour, zeroRange } from '../../_shared/figure-helpers'

const HORIZON = 500
const START_MEANS = [0.55, 0.45, 0.3]
/** Interior grid for densities and the probability that each arm is best. */
const GRID = toFlat(linspace(0.0025, 0.9975, 200))
const DX = GRID[1] - GRID[0]

/** The Beta(a, b) density on the grid. */
function betaPdf(a: number, b: number): number[] {
  return Array.from(toFlat(beta(a, b).prob(GRID)))
}

/** P(arm i has the largest mean) under independent Beta posteriors: ∫ f_i(x) Π_{j≠i} F_j(x) dx on the grid. */
function probBest(counts: number[], sums: number[]): number[] {
  const pdfs = counts.map((n, i) => betaPdf(1 + sums[i], 1 + n - sums[i]))
  const cdfs = pdfs.map((f) => {
    let acc = 0
    return f.map((v) => (acc += v * DX))
  })
  const raw = pdfs.map((f, i) =>
    f.reduce((acc, v, g) => {
      let prod = v
      for (let j = 0; j < pdfs.length; j++) if (j !== i) prod *= cdfs[j][g]
      return acc + prod * DX
    }, 0),
  )
  const total = raw.reduce((a, b) => a + b, 0)
  return raw.map((v) => v / total)
}

type Trajectory = {
  n: number[][]
  s: number[][]
  /** Posterior draws used to choose the arm in round t + 1, and the arm chosen. */
  draws: number[][]
  chosen: number[]
  best: number[][]
}

function runThompson(means: number[], seed: number): Trajectory {
  const k = means.length
  const env = seededRand(seed * 7919)
  const agent = seededRand(seed * 104729 + 1)
  const n = new Array<number>(k).fill(0)
  const s = new Array<number>(k).fill(0)
  const out: Trajectory = { n: [], s: [], draws: [], chosen: [], best: [] }
  for (let t = 0; t <= HORIZON; t++) {
    const draws = n.map((c, i) => sampleBeta(1 + s[i], 1 + c - s[i], agent))
    const arm = draws.indexOf(Math.max(...draws))
    out.n.push(n.slice())
    out.s.push(s.slice())
    out.draws.push(draws)
    out.chosen.push(arm)
    out.best.push(probBest(n, s))
    const rewards = means.map((m) => (env.uniform() < m ? 1 : 0))
    n[arm] += 1
    s[arm] += rewards[arm]
  }
  return out
}

/**
 * Thompson sampling on three Bernoulli arms, one round at a time: the Beta posteriors, the draw from each and the arm
 * whose draw is largest; and, over the rounds, the posterior probability that each arm is the best.
 */
export function TsPosterior() {
  const tk = useTokens()
  const [means, setMeans] = useState(START_MEANS)
  const { values, set } = useParams({ seed: 2 })
  const seed = values.seed

  const meansKey = means.join(',')
  const traj = useMemo(() => runThompson(meansKey.split(',').map(Number), seed), [meansKey, seed])
  // A new seed or mean is a new problem: the walk-through restarts at round 0.
  const playback = usePlayback(HORIZON + 1, { fps: 60 })
  const { pause, seek } = playback
  const problem = `${meansKey}/${seed}`
  useEffect(() => {
    pause()
    seek(0)
  }, [problem, pause, seek])

  const t = Math.min(playback.frame, HORIZON)
  const n = traj.n[t]
  const s = traj.s[t]
  const draws = traj.draws[t]
  const chosen = traj.chosen[t]
  const pBest = traj.best[t]

  const densities = useMemo(() => means.map((_, i) => betaPdf(1 + s[i], 1 + n[i] - s[i])), [means, n, s])
  const densityY = useHeldRange(zeroRange(densities.flat()))
  const buildDensity = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = means.map((_, i) => ({
        name: `arm ${i + 1}: $\\mathrm{Beta}(${1 + s[i]}, ${1 + n[i] - s[i]})$`,
        x: GRID,
        y: densities[i],
        colour: slotColour(tk, i),
        width: 2,
        area: true,
      }))
      const dots: PointSet[] = means.map((_, i) => ({
        name: `arm ${i + 1}: draw $\\tilde{\\theta}$`,
        x: [draws[i]],
        y: [0],
        colour: slotColour(tk, i),
        size: 9,
      }))
      dots.push({
        name: 'largest draw: pulled',
        x: [draws[chosen]],
        y: [0],
        colour: tk.fg,
        symbol: 'diamond',
        size: 12,
      })
      return cartesian([lines(curves), points(dots)], {
        figure: fig,
        x: { label: 'mean $\\theta$', limits: [0, 1] },
        y: { label: 'posterior density', limits: densityY },
      })
    },
    [means, s, n, densities, draws, chosen, densityY, tk],
  )

  const rounds = useMemo(() => Array.from({ length: HORIZON + 1 }, (_, i) => i), [])
  const buildHistory = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            means.map((_, i) => ({
              name: `$P$(arm ${i + 1} is best)`,
              x: rounds,
              y: traj.best.map((b) => b[i]),
              colour: slotColour(tk, i),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [0, HORIZON] },
          y: { label: '$P$(best | data)', limits: [0, 1] },
        },
      ),
    [means, rounds, traj, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Thompson sampling, one round at a time"
      caption="Three Bernoulli arms with uniform $\mathrm{Beta}(1, 1)$ priors. Top: each arm's posterior after $t$ rounds, the draw $\tilde{\theta}$ from each posterior (dots on the axis) and the pulled arm, whose draw is largest (ink diamond). The vertical guides are the true means $\mu_1$, $\mu_2$, $\mu_3$; drag one (each in its arm's colour) to change the problem. Play the rounds with the player or step through them. Early on the posteriors overlap and every arm is drawn highest sometimes; as the best arm's posterior sharpens it wins almost every draw. Bottom: the posterior probability that each arm is best, which is exactly the probability that Thompson sampling pulls it next. Drag the amber guide to move through the rounds."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={40} step={1} integer />
          <Player controller={playback} stamp={(k) => `round t = ${k}`} />
        </div>
      }
      readouts={[
        ...means.map((_, i) => ({
          label: `arm ${i + 1}: pulls, successes`,
          value: `${n[i]}, ${s[i]} (P best ${formatNumber(pBest[i])})`,
        })),
        { label: `pulled in round ${t + 1}`, value: `arm ${chosen + 1}` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.4}
          build={buildDensity}
          overlay={
            <>
              {means.map((m, i) => (
                <DraggableLine
                  key={i}
                  axis="x"
                  value={m}
                  onChange={(x) =>
                    setMeans((prev) =>
                      prev.map((v, j) => (j === i ? Math.min(0.95, Math.max(0.05, Math.round(x * 100) / 100)) : v)),
                    )
                  }
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  label={`$\\mu_{${i + 1}}$`}
                  colour={slotColour(tk, i)}
                />
              ))}
            </>
          }
        />
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={2}
          build={buildHistory}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={t}
              onChange={(x) => seek(Math.max(0, Math.min(HORIZON, Math.round(x))))}
              min={0}
              max={HORIZON}
              step={1}
              label="round"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
