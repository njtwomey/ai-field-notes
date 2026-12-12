/**
 * TrueSkill on omai-engine: one two-player update (`trueskillUpdate` from omai-engine/pgm, with p(outcome), v and w
 * from the truncated performance difference, `truncatedNormalMoments`), and expectation propagation over a fixed set of
 * matches (`trueskillThroughTimeAlgorithm` with no drift, stepped one match at a time).
 */
import { useCallback, useEffect, useMemo } from 'react'
import { normal } from 'omai-engine/dists'
import { type SkillGaussian, trueskillThroughTimeAlgorithm, truncatedNormalMoments } from 'omai-engine/message-passing'
import { ndtri } from 'omai-engine/numerics/special'
import { trueskillUpdate, type TrueSkillRating } from 'omai-engine/pgm'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const X = Array.from(toFlat(linspace(0, 50, 401)))
const pdf = (r: TrueSkillRating) => Array.from(toFlat(normal(r.mu, r.sigma).prob(X)))
const BETA = 25 / 6
type Outcome = 'win' | 'draw' | 'loss'
const OUTCOMES: { value: Outcome; label: string }[] = [
  { value: 'win', label: 'win' },
  { value: 'draw', label: 'draw' },
  { value: 'loss', label: 'loss' },
]

/** A colour dot before a readout's label (the series colour of the player). */
const Dot = ({ colour, children }: { colour: string; children: string }) => (
  <span className="inline-flex items-center gap-1.5">
    <span className="inline-block size-2 rounded-full" style={{ background: colour }} />
    {children}
  </span>
)

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-2">
      {groups.map((g) => (
        <div key={g.title} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/**
 * The outcome's probability and TrueSkill's v and w: the performance difference d of the winner over the loser is
 * N(Δμ, c²) with c² = 2β² + σ₁² + σ₂²; a win truncates it to d > ε, a draw to |d| < ε. v is the shift of its mean in
 * units of c, w the share of its variance removed.
 */
function outcomeTerms(diff: number, c2: number, eps: number, draw: boolean) {
  try {
    const m = truncatedNormalMoments(diff, c2, draw ? -eps : eps, draw ? eps : Number.POSITIVE_INFINITY)
    return { probability: Math.exp(m.logMass), v: (m.mean - diff) / Math.sqrt(c2), w: 1 - m.variance / c2 }
  } catch {
    // A draw with no draw margin has no mass.
    return { probability: 0, v: Number.NaN, w: Number.NaN }
  }
}

/** One two-player TrueSkill update: priors, outcome, posteriors. */
export function MatchSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({ mu1: 25, sd1: 25 / 3, mu2: 30, sd2: 4, outcome: 'win' as Outcome, pDraw: 0.1 })
  const { mu1, sd1, mu2, sd2, outcome, pDraw } = s
  const r1 = useMemo(() => ({ mu: mu1, sigma: sd1 }), [mu1, sd1])
  const r2 = useMemo(() => ({ mu: mu2, sigma: sd2 }), [mu2, sd2])
  const u = useMemo(() => {
    const env = { beta: BETA, drawProbability: pDraw, tau: 0 }
    const first = outcome !== 'loss'
    const [[w], [l]] = first
      ? trueskillUpdate([r1], [r2], outcome === 'draw', env)
      : trueskillUpdate([r2], [r1], false, env)
    const player1 = first ? w : l
    const player2 = first ? l : w
    const c2 = 2 * BETA * BETA + sd1 * sd1 + sd2 * sd2
    // The draw margin of TrueSkill: P(draw) = pDraw between equals, ε = Φ⁻¹((p + 1)/2) √2 β.
    const eps = item(ndtri((pDraw + 1) / 2)) * Math.SQRT2 * BETA
    const diff = first ? mu1 - mu2 : mu2 - mu1
    return { player1, player2, ...outcomeTerms(diff, c2, eps, outcome === 'draw') }
  }, [r1, r2, outcome, pDraw, mu1, mu2, sd1, sd2])
  const curves = useMemo(
    () => ({ b1: pdf(r1), a1: pdf(u.player1), b2: pdf(r2), a2: pdf(u.player2) }),
    [r1, r2, u.player1, u.player2],
  )
  const top = extentOf([...curves.b1, ...curves.a1, ...curves.b2, ...curves.a2])?.[1] ?? 0.1
  const yRange = useHeldRange(niceRange(padRange([0, top], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'player 1 before', x: X, y: curves.b1, colour: tk.tab0, dash: 'dashed' },
            { name: 'player 1 after', x: X, y: curves.a1, colour: tk.tab0 },
            { name: 'player 2 before', x: X, y: curves.b2, colour: tk.tab1, dash: 'dashed' },
            { name: 'player 2 after', x: X, y: curves.a2, colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'skill', limits: [0, 50] }, y: { label: 'density', limits: yRange } },
      ),
    [curves, yRange, tk],
  )
  const f = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '—')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A TrueSkill match update"
      purpose="An upset moves the ratings far and shrinks the uncertain player's sd most; an expected result barely moves them."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · player 1" columns={2}>
            <NumberField label="mean" value={mu1} onChange={(v) => set({ mu1: v })} min={5} max={45} step={0.5} />
            <NumberField label="sd" value={sd1} onChange={(v) => set({ sd1: v })} min={1} max={12} step={0.1} />
          </ControlPanel>
          <ControlPanel title="2 · player 2" columns={2}>
            <NumberField label="mean" value={mu2} onChange={(v) => set({ mu2: v })} min={5} max={45} step={0.5} />
            <NumberField label="sd" value={sd2} onChange={(v) => set({ sd2: v })} min={1} max={12} step={0.1} />
          </ControlPanel>
          <ControlPanel title="3 · the match" columns={2}>
            <Select
              label="player 1's result"
              value={outcome}
              options={OUTCOMES}
              onChange={(v) => set({ outcome: v })}
            />
            <NumberField
              label="draw probability"
              value={pDraw}
              onChange={(v) => set({ pDraw: v })}
              min={0}
              max={0.5}
              step={0.01}
            />
          </ControlPanel>
        </div>
      }
      caption="Skills are Gaussian beliefs; performances add N(0, β²) noise with β = 25/6, and a draw means the performances differ by less than the draw margin ε. The update (Herbrich et al. 2007; omai-engine trueskillUpdate with no dynamics) truncates the performance difference to the observed outcome and moment-matches: v shifts the means and w shrinks the variances, each player in proportion to their own variance. The default is an upset: the weaker, less certain player 1 beats player 2."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.5} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: 'update',
              items: [
                { label: 'p(this outcome)', value: f(u.probability) },
                { label: 'v, w', value: `${f(u.v)}, ${f(u.w)}` },
              ],
            },
            {
              title: 'after',
              items: [
                {
                  label: <Dot colour={tk.tab0}>player 1</Dot>,
                  value: `${formatNumber(u.player1.mu)} ± ${formatNumber(u.player1.sigma)}`,
                },
                {
                  label: <Dot colour={tk.tab1}>player 2</Dot>,
                  value: `${formatNumber(u.player2.mu)} ± ${formatNumber(u.player2.sigma)}`,
                },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}

const PLAYERS = ['Ann', 'Bo', 'Cy', 'Di']
const MATCHES = [
  { winner: 0, loser: 1 },
  { winner: 1, loser: 2 },
  { winner: 2, loser: 3 },
  { winner: 3, loser: 0 },
  { winner: 0, loser: 2 },
  { winner: 1, loser: 3, draw: true },
]
const PRIOR: SkillGaussian = { mean: 25, sd: 25 / 3 }

/** One frame of the walk-through: the match just updated (-1: the priors), the sweep and pass, and every rating. */
interface Update {
  readonly match: number
  readonly sweep: number
  readonly direction: 'forward' | 'backward' | undefined
  readonly skills: readonly SkillGaussian[]
  readonly converged: boolean
}

/** EP over a fixed set of matches: the first forward pass is online TrueSkill; later passes revise early matches. */
export function MatchSetSpecimen() {
  const tk = useTokens()
  const colours = [tk.tab0, tk.tab1, tk.tab2, tk.tab3]
  const run = useMemo(() => {
    const alg = trueskillThroughTimeAlgorithm(
      MATCHES.map((m) =>
        m.draw ? { teams: [m.winner, m.loser], scores: [1, 1], time: 0 } : { teams: [m.winner, m.loser], time: 0 },
      ),
      { players: PLAYERS.length, prior: PRIOR, beta: BETA, gamma: 0, drawProbability: 0.1 },
    )
    const updates: Update[] = [
      { match: -1, sweep: 0, direction: undefined, skills: PLAYERS.map(() => PRIOR), converged: false },
    ]
    // Keep the match updates (the prior links between them change nothing once every skill has its prior).
    for (const { state } of iterate(alg, { maxSteps: 1000, seed: 0 })) {
      if (state.match < 0 && !state.converged) continue
      // A skill whose prior link has not run yet is still at its prior.
      const skills = PLAYERS.map((_, p) => {
        const k = state.skills.find((e) => e.player === p)
        return k && Number.isFinite(k.mean) ? k : PRIOR
      })
      updates.push({
        match: state.match,
        sweep: state.sweep,
        direction: state.direction,
        skills,
        converged: state.converged,
      })
      if (state.converged) break
    }
    return updates
  }, [])
  const count = run.length
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const step = Math.min(playback.frame, count - 1)
  const index = useMemo(() => run.map((_, k) => k), [run])
  const series = useMemo(() => PLAYERS.map((_, p) => run.map((u) => u.skills[p].mean)), [run])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(PLAYERS.map((name, p) => ({ name, x: index, y: series[p], colour: colours[p], markers: true })))],
        { figure: fig, x: { label: 'update', limits: [0, count - 1] }, y: { label: 'mean skill' } },
      ),
    // colours are the tokens
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [index, series, count, tk],
  )
  const s = run[step]
  const m = s.match >= 0 ? MATCHES[s.match] : null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EP over a set of matches"
      purpose="Treating skills as fixed across the matches, EP revisits each match until the ratings agree with all of them."
      controls={<Player controller={playback} stamp={(i) => `update ${i}`} />}
      playback={playback}
      readouts={[
        {
          label: 'this update',
          value: m
            ? `${PLAYERS[m.winner]} ${m.draw ? 'draws with' : 'beats'} ${PLAYERS[m.loser]} (sweep ${s.sweep + 1}, ${s.direction ?? ''} pass)`
            : 'priors',
        },
        ...PLAYERS.map((name, p) => ({
          label: <Dot colour={colours[p]}>{name}</Dot>,
          value: `${formatNumber(s.skills[p].mean)} ± ${formatNumber(s.skills[p].sd)}`,
        })),
        { label: 'converged', value: s.converged ? `yes, after ${s.sweep} sweeps` : 'not yet' },
      ]}
      caption="Play from the priors, or drag the vertical line. Six matches among four players: Ann beats Bo, Bo beats Cy, Cy beats Di, Di beats Ann, Ann beats Cy, Bo draws with Di (omai-engine trueskillThroughTimeAlgorithm with no drift, so each player has one skill; β = 25/6, draw probability 0.1). The first six updates, a forward pass through the matches, are online TrueSkill without dynamics; its ratings depend on the order. A backward pass then carries what later matches say to earlier ones, and each further sweep (forward and back) removes each match's old contribution (its site) and applies it again with what the other matches have taught, until the ratings stop moving (EP's fixed point, as in TrueSkill Through Time)."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.5}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={step}
            onChange={(v) => {
              pause()
              seek(Math.max(0, Math.min(count - 1, Math.round(v))))
            }}
            min={0}
            max={count - 1}
            step={1}
            label="now"
          />
        }
      />
    </FigureFrame>
  )
}
