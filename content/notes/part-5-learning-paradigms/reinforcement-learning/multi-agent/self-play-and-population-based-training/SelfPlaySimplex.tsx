import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  equilibriumOf,
  fictitiousTrace,
  hedgeTrace,
  latestResponseTrace,
  psroTrace,
  type SelfPlayGame,
  type SelfPlayRule,
  type SelfPlayTrace,
  selfPlayGame,
  toTriangle,
} from '../_shared/self-play'

const GAMES: { value: SelfPlayGame; label: string }[] = [
  { value: 'rps', label: 'rock-paper-scissors' },
  { value: 'weighted', label: 'rock beats scissors by 2' },
]
const RULES: { value: SelfPlayRule; label: string }[] = [
  { value: 'latest', label: 'beat the latest self' },
  { value: 'fictitious', label: 'fictitious self-play' },
  { value: 'hedge', label: 'Hedge in self-play' },
  { value: 'psro', label: 'PSRO' },
]
const CORNERS = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
].map(toTriangle)
const OUTLINE = [...CORNERS, CORNERS[0]!]
const FLOOR = 1e-4
const pct = (p: readonly number[]) => p.map((v) => formatNumber(Number(v.toFixed(3)))).join(', ')

/**
 * One learner trained against itself in a three-action zero-sum game by four rules (`../_shared/self-play`, on engine
 * best responses, fictitious play, multiplicative weights and zero-sum solving): its strategy and the time average of
 * its strategies on the simplex, and the exploitability of the average against the iteration.
 */
export function SelfPlaySimplex() {
  const t = useTokens()
  const { values, set } = useParams({
    game: 'rps' as SelfPlayGame,
    rule: 'fictitious' as SelfPlayRule,
    iterations: 300,
    rate: 0.1,
  })
  const { game, rule, iterations, rate } = values
  const g = useMemo(() => selfPlayGame(game), [game])
  const traces = useMemo<Record<SelfPlayRule, SelfPlayTrace>>(
    () => ({
      latest: latestResponseTrace(g, iterations),
      fictitious: fictitiousTrace(g, iterations),
      hedge: hedgeTrace(g, iterations, rate),
      psro: psroTrace(g, Math.min(iterations, 20)),
    }),
    [g, iterations, rate],
  )
  const eq = useMemo(() => equilibriumOf(g), [g])
  const trace = traces[rule]
  const n = trace.current.length
  const walk = usePlayback(n, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const f = Math.min(walk.frame, n - 1)
  const colour = useMemo<Record<SelfPlayRule, string>>(
    () => ({ latest: t.tab0, fictitious: t.tab1, hedge: t.tab2, psro: t.tab3 }),
    [t],
  )

  const buildSimplex = useCallback(
    (fig: Figure) => {
      const cur = trace.current.slice(0, f + 1).map(toTriangle)
      const avg = trace.average.slice(0, f + 1).map(toTriangle)
      const here = toTriangle(trace.current[f] ?? eq)
      const mean = toTriangle(trace.average[f] ?? eq)
      const star = toTriangle(eq)
      return cartesian(
        [
          lines([
            { name: 'simplex', x: OUTLINE.map((p) => p[0]), y: OUTLINE.map((p) => p[1]), colour: t.muted, width: 1 },
            {
              name: 'strategy',
              x: cur.map((p) => p[0]),
              y: cur.map((p) => p[1]),
              colour: colour[rule],
              width: 1,
              opacity: 0.45,
            },
            {
              name: 'time average',
              x: avg.map((p) => p[0]),
              y: avg.map((p) => p[1]),
              colour: colour[rule],
              width: 2.2,
            },
          ]),
          points([
            {
              name: 'corners',
              x: CORNERS.map((p) => p[0]),
              y: CORNERS.map((p) => p[1] + (p[1] > 0 ? 0.06 : -0.06)),
              colour: t.fg,
              symbol: 'none',
              labels: ['rock', 'paper', 'scissors'],
            },
            { name: 'this iteration', x: [here[0]], y: [here[1]], colour: colour[rule], size: 9 },
            { name: 'average now', x: [mean[0]], y: [mean[1]], colour: colour[rule], symbol: 'triangle', size: 9 },
            { name: 'Nash equilibrium', x: [star[0]], y: [star[1]], colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: 'strategy on the simplex',
          x: { limits: [-0.1, 1.1], show: false, splitLine: false },
          y: { limits: [-0.12, 0.95], show: false, splitLine: false },
        },
      )
    },
    [trace, f, eq, rule, t, colour],
  )

  const buildGap = useCallback(
    (fig: Figure) => {
      const xs = (k: number) => Array.from({ length: k }, (_, i) => i)
      return cartesian(
        [
          lines([
            ...RULES.map((r) => ({
              name: `${r.label}: average`,
              x: xs(traces[r.value].averageGap.length),
              y: traces[r.value].averageGap.map((v) => Math.max(FLOOR, v)),
              colour: colour[r.value],
              width: r.value === rule ? 2.4 : 1.2,
            })),
            {
              name: 'chosen rule: current strategy',
              x: xs(trace.currentGap.length),
              y: trace.currentGap.map((v) => Math.max(FLOOR, v)),
              colour: colour[rule],
              width: 1,
              dash: 'dashed',
            },
            { name: 'this iteration', x: [f, f], y: [FLOOR, 2], colour: t.muted, width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'exploitability',
          x: { label: 'iteration', limits: [0, iterations] },
          y: { label: 'gain of a best response (log)', scale: 'log', limits: [FLOOR, 2] },
        },
      )
    },
    [traces, trace, rule, f, iterations, t, colour],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Self-play in rock-paper-scissors"
      caption={`A learner plays a symmetric zero-sum game against copies of itself. Beat the latest self: each iteration the learner is replaced by a best response to its previous version, so rock gives way to paper, paper to scissors and scissors to rock, for ever. Fictitious self-play best-responds to the average of all its past strategies (omai fictitiousPlay); the average spirals in to the equilibrium. Hedge in self-play moves the strategy by multiplicative weights with step size $\\eta$ (omai multiplicativeWeights); the strategy itself circles the equilibrium while its average converges. PSRO keeps a population of pure strategies, solves the game restricted to the population for a mixture over it (omai solveZeroSum), and adds a best response to that mixture; it stops after two additions, when the population holds all three actions. Left: the chosen rule's strategy (thin), its time average (thick) and the Nash equilibrium (diamond) on the triangle of mixed strategies. Right: the exploitability, the payoff a best response earns against the strategy, of each rule's average (thick for the chosen rule) and of the chosen rule's current strategy (dashed); values below ${FLOOR} are drawn at ${FLOOR}. With rock beating scissors by 2 the equilibrium is (1/4, 1/2, 1/4), and the latest-self cycle averages to (1/3, 1/3, 1/3), which a best response exploits for 1/3. Play or scrub the iterations with the player.`}
      controls={
        <>
          <Select label="game" value={game} options={GAMES} onChange={(v) => set({ game: v })} />
          <Choice label="rule" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          <NumberField
            label="iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={20}
            max={3000}
            step={10}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="Hedge step size $\eta$"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.005}
            max={1}
            step={0.005}
            ladder={[0.02, 0.1, 0.5]}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `iteration ${i}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'strategy (rock, paper, scissors)', value: pct(trace.current[f] ?? []) },
        { label: 'time average', value: pct(trace.average[f] ?? []) },
        { label: 'Nash equilibrium', value: pct(eq) },
        {
          label: 'exploitability: strategy / average',
          value: `${formatNumber(Number((trace.currentGap[f] ?? 0).toPrecision(3)))} / ${formatNumber(Number((trace.averageGap[f] ?? 0).toPrecision(3)))}`,
        },
        ...(rule === 'psro'
          ? [
              {
                label: 'population',
                value: (trace.population?.[f] ?? []).map((k) => ['rock', 'paper', 'scissors'][k]).join(', '),
              },
            ]
          : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart className="min-w-0" square build={buildSimplex} />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildGap} />
      </div>
    </FigureFrame>
  )
}
