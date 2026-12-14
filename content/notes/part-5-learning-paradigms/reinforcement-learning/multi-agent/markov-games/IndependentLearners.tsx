import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { equilibria, type GameId, independentQTrace, PRESETS } from '../_shared/matrix-learners'

const GAMES = (Object.keys(PRESETS) as GameId[]).map((id) => ({ value: id, label: PRESETS[id].label }))
const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/**
 * Two independent Q-learners in a repeated 2 x 2 game (engine `independentLearners` of `qLearning`, in
 * `../_shared/matrix-learners`): the shares of the four joint actions over a trailing window, and each player's
 * preference for its first action, against the round.
 */
export function IndependentLearners() {
  const t = useTokens()
  const start = PRESETS.prisoners
  const { values, set } = useParams({
    game: 'prisoners' as GameId,
    a00: start.a[0]![0]!,
    a01: start.a[0]![1]!,
    a10: start.a[1]![0]!,
    a11: start.a[1]![1]!,
    b00: start.b[0]![0]!,
    b01: start.b[0]![1]!,
    b10: start.b[1]![0]!,
    b11: start.b[1]![1]!,
    alpha: 0.1,
    epsilon: 0.1,
    rounds: 3000,
    seed: 1,
  })
  const { game, alpha, epsilon, rounds, seed } = values
  const a = useMemo(
    () => [
      [values.a00, values.a01],
      [values.a10, values.a11],
    ],
    [values.a00, values.a01, values.a10, values.a11],
  )
  const b = useMemo(
    () => [
      [values.b00, values.b01],
      [values.b10, values.b11],
    ],
    [values.b00, values.b01, values.b10, values.b11],
  )
  const names = PRESETS[game].actions
  const trace = useMemo(
    () => independentQTrace({ a, b, alpha, epsilon, rounds, window: 100, seed }),
    [a, b, alpha, epsilon, rounds, seed],
  )
  const eq = useMemo(() => equilibria(a, b), [a, b])
  const jointName = useCallback((j: number) => `(${names[Math.floor(j / 2)]}, ${names[j % 2]})`, [names])

  const choose = (id: GameId) => {
    const p = PRESETS[id]
    set({
      game: id,
      a00: p.a[0]![0]!,
      a01: p.a[0]![1]!,
      a10: p.a[1]![0]!,
      a11: p.a[1]![1]!,
      b00: p.b[0]![0]!,
      b01: p.b[0]![1]!,
      b10: p.b[1]![0]!,
      b11: p.b[1]![1]!,
    })
  }

  const buildShares = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            trace.share.map((y, j) => ({
              name: jointName(j),
              x: trace.t,
              y,
              colour: [t.tab0, t.tab1, t.tab2, t.tab3][j] ?? t.fg,
              width: 1.6,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'joint actions in the last 100 rounds',
          x: { label: 'round', limits: [1, rounds] },
          y: { label: 'share', limits: [0, 1] },
        },
      ),
    [trace, rounds, t, jointName],
  )
  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `row player: $Q$(${names[0]}) $-$ $Q$(${names[1]})`,
              x: trace.t,
              y: trace.t.map((_, i) => (trace.q[0]?.[0]?.[i] ?? 0) - (trace.q[0]?.[1]?.[i] ?? 0)),
              colour: t.tab4,
              width: 1.6,
            },
            {
              name: `column player: $Q$(${names[0]}) $-$ $Q$(${names[1]})`,
              x: trace.t,
              y: trace.t.map((_, i) => (trace.q[1]?.[0]?.[i] ?? 0) - (trace.q[1]?.[1]?.[i] ?? 0)),
              colour: t.tab6,
              width: 1.6,
            },
            { name: 'indifferent', x: [1, rounds], y: [0, 0], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'each player’s preference for its first action',
          x: { label: 'round', limits: [1, rounds] },
          y: { label: 'difference of action values' },
        },
      ),
    [trace, rounds, t, names],
  )

  const payoff = (key: 'a00' | 'a01' | 'a10' | 'a11' | 'b00' | 'b01' | 'b10' | 'b11', label: string) => (
    <NumberField
      label={label}
      value={values[key]}
      onChange={(v) => set({ [key]: v } as Partial<typeof values>)}
      min={-50}
      max={50}
      step={1}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Independent Q-learners in a repeated matrix game"
      caption={`Two players repeat a 2 × 2 game. Each keeps a Q-value for each of its own actions, updates it towards the payoff it just received with step size $\\alpha$ (discount 0), and plays the greedy action except with probability $\\varepsilon$, when it plays at random (omai independentLearners with qLearning). Neither sees the other's action, so each faces a bandit whose payoffs change as the other learns. Left: the share of each joint action over the last 100 rounds. Right: each player's $Q$(first action) $-$ $Q$(second action); the sign is its greedy action. In the prisoner's dilemma both learn to defect, the only Nash equilibrium. In the stag hunt they usually settle on (hare, hare), the risk-dominant equilibrium, though (stag, stag) pays both more. In matching pennies the greedy actions chase each other and the shares hover near the mixed equilibrium's 1/4 each without settling. Edit the payoffs (row player's, column player's) to try other games.`}
      controls={
        <>
          <Select label="game" value={game} options={GAMES} onChange={choose} />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.3]}
          />
          <NumberField
            label="exploration $\varepsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.3]}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={100}
            max={20000}
            step={100}
            integer
            ladder={[1000, 3000, 10000]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <div className="grid w-full grid-cols-2 gap-2 sm:grid-cols-4">
            {payoff('a00', `row: (${names[0]}, ${names[0]})`)}
            {payoff('a01', `row: (${names[0]}, ${names[1]})`)}
            {payoff('a10', `row: (${names[1]}, ${names[0]})`)}
            {payoff('a11', `row: (${names[1]}, ${names[1]})`)}
            {payoff('b00', `column: (${names[0]}, ${names[0]})`)}
            {payoff('b01', `column: (${names[0]}, ${names[1]})`)}
            {payoff('b10', `column: (${names[1]}, ${names[0]})`)}
            {payoff('b11', `column: (${names[1]}, ${names[1]})`)}
          </div>
        </>
      }
      readouts={[
        {
          label: `Nash equilibria: P(row plays ${names[0]}), P(column plays ${names[0]}) $\\to$ payoffs`,
          value:
            eq.length === 0
              ? 'none found'
              : eq.map((e) => `(${fmt(e.p)}, ${fmt(e.q)}) → (${e.payoffs.map(fmt).join(', ')})`).join('; '),
        },
        {
          label: 'joint actions in the last quarter of the run',
          value: trace.final.map((v, j) => `${jointName(j)} ${Math.round(v * 100)}%`).join(', '),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildShares} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildValues} />
      </div>
    </FigureFrame>
  )
}
