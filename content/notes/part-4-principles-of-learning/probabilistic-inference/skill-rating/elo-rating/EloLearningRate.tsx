import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eloExpected, eloUpdate } from 'omai-engine/pgm'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const N = 400
const JUMP_AT = 150
const BASE = 1500
const SCALE = 400 / Math.LN10
const GAMES = Array.from({ length: N + 1 }, (_, g) => g)

/**
 * One player meets opponents rated exactly at their true strength of 1500. The player's true rating is 1500 until game
 * 150 and `after` from then on. Every game is a Bernoulli draw from the logistic Elo model with the true ratings.
 */
function simulate(K: number, after: number, seed: number): number[] {
  const r = new Generator(keyFromPath(0, seed))
  const out = [BASE]
  let R = BASE
  for (let g = 1; g <= N; g++) {
    const truth = g <= JUMP_AT ? BASE : after
    const s = item(r.uniform([])) < eloExpected(truth, BASE) ? 1 : 0
    R = eloUpdate(R, BASE, s, K)[0]
    out.push(R)
  }
  return out
}

/** Standard deviation of the rating over a long run at a fixed true rating equal to the opponents'. */
function stationarySd(K: number, seed: number, games = 5000): number {
  const r = new Generator(keyFromPath(0, seed + 1000))
  let R = BASE
  let sum = 0
  let sum2 = 0
  for (let g = 0; g < games; g++) {
    R = eloUpdate(R, BASE, item(r.uniform([])) < 0.5 ? 1 : 0, K)[0]
    sum += R
    sum2 += R * R
  }
  const m = sum / games
  return Math.sqrt(sum2 / games - m * m)
}

/** Games for the noise-free (expected) rating path to cover 63% of the jump. */
function meanPathTime(K: number, after: number): number {
  const p = eloExpected(after, BASE)
  const target = BASE + 0.632 * (after - BASE)
  let R = BASE
  for (let g = 1; g <= 10000; g++) {
    R = eloUpdate(R, BASE, p, K)[0]
    if (after >= BASE ? R >= target : R <= target) return g
  }
  return Infinity
}

export function EloLearningRate() {
  const t = useTokens()
  const { values: state, set } = useParams({ K: 32, after: 1700, seed: 1 })

  const res = useMemo(() => {
    const path = simulate(state.K, state.after, state.seed)
    const slow = simulate(10, state.after, state.seed)
    const p = eloExpected(state.after, BASE)
    return {
      path,
      slow,
      reach: state.after === BASE ? 0 : meanPathTime(state.K, state.after),
      noise: stationarySd(state.K, state.seed),
      theoryNoise: Math.sqrt((state.K * SCALE) / 2),
      theoryTime: SCALE / (state.K * p * (1 - p)),
    }
  }, [state.K, state.after, state.seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true rating',
              x: [0, JUMP_AT, JUMP_AT, N],
              y: [BASE, BASE, state.after, state.after],
              colour: t.fg,
              dash: 'dashed',
              width: 2,
            },
            { name: '$K = 10$', x: GAMES, y: res.slow, colour: t.muted, width: 1, opacity: 0.7 },
            { name: `$K = ${state.K}$`, x: GAMES, y: res.path, colour: t.tab0, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'game', limits: [0, N] }, y: { label: 'rating', limits: [1200, 2000] } },
      ),
    [res, state.after, state.K, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The $K$-factor is a learning rate"
      caption="A player meets opponents rated at their true 1500. The player's true rating (ink, dashed) jumps at game 150; drag the dashed line after the jump to set the new level. The blue line is the Elo rating with the chosen $K$ and the thin grey line the rating with $K = 10$. A large $K$ follows the jump quickly but jitters around the truth; a small $K$ is smooth but slow. The rating noise grows like the square root of $K$, and the time to adapt shrinks like $1/K$."
      controls={
        <>
          <NumberField label="$K$" value={state.K} onChange={(v) => set({ K: v })} min={2} max={64} step={1} integer />
          <NumberField
            label="true rating after game 150"
            value={state.after}
            onChange={(v) => set({ after: v })}
            min={1300}
            max={1900}
            step={10}
            integer
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'rating sd over 5000 games at a fixed truth', value: formatNumber(res.noise) },
        { label: 'theory $\\sqrt{K s / 2}$', value: formatNumber(res.theoryNoise) },
        { label: 'expected path: games to cover 63% of the jump', value: String(res.reach) },
        { label: 'theory $s / (K p(1 - p))$', value: formatNumber(res.theoryTime) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="y"
            value={state.after}
            span={[JUMP_AT, N]}
            min={1300}
            max={1900}
            step={10}
            label="after"
            onChange={(v) => set({ after: Math.round(Math.min(1900, Math.max(1300, v)) / 10) * 10 })}
          />
        }
      />
    </FigureFrame>
  )
}
