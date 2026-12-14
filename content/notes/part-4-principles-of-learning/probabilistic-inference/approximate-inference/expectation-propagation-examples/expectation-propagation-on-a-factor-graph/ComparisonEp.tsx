import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { comparisonEp } from '../_shared/comparisons'
import { grid, logNormalCdf, normalLogPdf, normalPdf, toMoments } from '../_shared/ep'

const GAMES = [
  { winner: 0, loser: 1 },
  { winner: 1, loser: 2 },
]
const NAMES = ['A', 'B', 'C']
const SWEEPS = 4
const UPDATES = GAMES.length * SWEEPS
/** Player frames per factor update; the marginals' means and variances are interpolated in between. */
const PER = 25
const PRIOR = NAMES.map(() => ({ mean: 0, variance: 1 }))
const XS = grid(-4, 4, 161)
const X_RANGE: [number, number] = [-4, 4]
const Y_LIMITS = { kind: 'auto', includeZero: true } as const
/** Data colour k of the site palette, one per player. */
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg
const G = grid(-5, 5, 61)

/** Exact marginals of the three skills, by summing the joint over a 61³ grid. */
/** A number for a readout, with round-off (|v| < 1e-9, e.g. B's exact mean, 0 by symmetry) shown as 0. */
const fmt = (v: number) => formatNumber(Math.abs(v) < 1e-9 ? 0 : v)

function exactMarginals(noiseVar: number) {
  const s = Math.sqrt(noiseVar)
  const marg = [0, 1, 2].map(() => new Array<number>(G.length).fill(0))
  const prior = G.map((g) => normalLogPdf(g, 0, 1))
  const game = G.map((a) => G.map((b) => logNormalCdf((a - b) / s)))
  let total = 0
  for (let i = 0; i < G.length; i++)
    for (let j = 0; j < G.length; j++)
      for (let k = 0; k < G.length; k++) {
        const p = Math.exp(prior[i] + prior[j] + prior[k] + game[i][j] + game[j][k])
        marg[0][i] += p
        marg[1][j] += p
        marg[2][k] += p
        total += p
      }
  const h = G[1] - G[0]
  return marg.map((m) => {
    const d = m.map((v) => v / (total * h))
    const mean = d.reduce((a, v, i) => a + v * G[i] * h, 0)
    const variance = d.reduce((a, v, i) => a + v * (G[i] - mean) ** 2 * h, 0)
    return { density: d, mean, variance }
  })
}

/**
 * Message passing, one game factor at a time, on the two-game factor graph, against the exact marginals. B's messages
 * from the two games are revised in turn until they agree.
 */
export function ComparisonEp() {
  const { values: state, set } = useParams({ noise: 1 })
  // The updates are the same for every noise level, so changing it keeps the frame.
  const playback = usePlayback(UPDATES * PER + 1, { fps: 60 })
  const u = playback.frame / PER
  const step = Math.round(u)
  const t = useTokens()

  const r = useMemo(
    () => ({
      steps: comparisonEp(3, GAMES, { mean: 0, variance: 1 }, state.noise, SWEEPS),
      exact: exactMarginals(state.noise),
    }),
    [state.noise],
  )

  const cur = step === 0 ? null : r.steps[step - 1]
  const after = (k: number) => (k === 0 ? PRIOR : r.steps[k - 1].marginals)
  const k = Math.floor(u)
  const [ma, mb] = [after(k), after(Math.min(UPDATES, k + 1))]
  const marginals = ma.map((a, j) => ({
    mean: a.mean + (u - k) * (mb[j].mean - a.mean),
    variance: a.variance + (u - k) * (mb[j].variance - a.variance),
  }))
  const build = useCallback(
    (fig: Figure) => {
      const series: Curve[] = [
        ...marginals.map((m, j) => ({
          name: `EP $s_${NAMES[j]}$`,
          x: XS,
          y: XS.map((x) => normalPdf(x, m.mean, m.variance)),
          colour: slotColour(t, j),
        })),
        ...r.exact.map((e, j) => ({
          name: `exact $s_${NAMES[j]}$`,
          x: G,
          y: e.density,
          colour: slotColour(t, j),
          dash: 'dashed' as const,
        })),
      ]
      return cartesian([lines(series)], {
        figure: fig,
        x: { label: 'skill', limits: X_RANGE },
        y: { label: 'density', limits: Y_LIMITS },
      })
    },
    [marginals, r.exact, t],
  )
  const g = cur ? GAMES[cur.game] : null
  const where =
    cur && g ? `sweep ${cur.sweep + 1}, game ${cur.game + 1} (${NAMES[g.winner]} beat ${NAMES[g.loser]})` : 'prior'
  const msg = cur ? cur.messages.map((m) => toMoments(m)) : null

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Messages on the comparison graph"
      playback={playback}
      controls={
        <>
          <NumberField
            label="performance noise $\sigma_n^2$"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={3}
            step={0.05}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `update ${Math.round(f / PER)} of ${UPDATES}`} />
          </div>
        </>
      }
      caption="Skill marginals as the factor updates play (solid) against the exact marginals from a grid over all three skills (dashed). Update 1 processes A's win over B with B's prior as its cavity. Update 2 processes B's win over C, with B already lowered by the first game. Update 3 revisits game 1 with the new cavity for B; after two sweeps nothing changes. Raise the performance noise $\sigma_n^2$ and the games say less."
      readouts={[
        { label: 'position', value: where },
        ...(cur && msg && g
          ? [
              {
                label: 'messages sent',
                value: `to ${NAMES[g.winner]}: N(${fmt(msg[0].mean)}, ${fmt(msg[0].variance)}); to ${NAMES[g.loser]}: N(${fmt(msg[1].mean)}, ${fmt(msg[1].variance)})`,
              },
            ]
          : []),
        ...marginals.map((m, j) => ({
          label: `$s_${NAMES[j]}$ EP / exact`,
          value: `${fmt(m.mean)} ± ${fmt(Math.sqrt(m.variance))} / ${fmt(r.exact[j].mean)} ± ${fmt(Math.sqrt(r.exact[j].variance))}`,
        })),
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
