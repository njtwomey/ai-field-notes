import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { exactMoveValues, POSITIONS, searchTrace } from '../_shared/tictactoe'

const CELL = [0, 1, 2]
const MARK = ['', 'X', 'O']
/** Board cell i (row by row from the top) as chart coordinates, row 0 at the top drawn highest. */
const at = (i: number): [number, number] => [i % 3, 2 - Math.floor(i / 3)]
const NAMES = ['top left', 'top', 'top right', 'left', 'centre', 'right', 'bottom left', 'bottom', 'bottom right']

/**
 * Monte Carlo tree search (omai `mctsAlgorithm`, UCT with random rollouts) on a tic-tac-toe position, one simulation
 * per frame: the share of root visits on the board, and the visits of every move against the simulations made.
 */
export function MctsWalk() {
  const t = useTokens()
  const { values, set } = useParams({ position: 'block' as string, c: 1.41, simulations: 500, seed: 1 })
  const { c, simulations, seed } = values
  const position = POSITIONS.find((p) => p.id === values.position) ?? POSITIONS[0]!
  const trace = useMemo(() => searchTrace(position, simulations, seed, { c }), [position, simulations, seed, c])
  const exact = useMemo(() => exactMoveValues(position), [position])
  const walk = usePlayback(trace.visits.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const f = Math.min(walk.frame, trace.visits.length - 1)
  const visits = trace.visits[f] ?? []
  const means = trace.means[f] ?? []
  const chosen = trace.chosen[f] ?? -1
  const colours = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5]

  const buildBoard = useCallback(
    (fig: Figure) => {
      const share = [2, 1, 0].map((r) =>
        CELL.map((col) => {
          const i = trace.actions.indexOf(3 * r + col)
          return i < 0 || f === 0 ? Number.NaN : (visits[i] ?? 0) / f
        }),
      )
      const marks = position.board.flatMap((m, i) => (m === 0 ? [] : [i]))
      const pick = trace.actions[chosen]
      return cartesian(
        [
          heatmap(share, {
            x: CELL,
            y: CELL,
            smooth: 'cells',
            range: [0, 1],
            ramp: palette.sequential,
            label: 'share of root visits',
          }),
          points([
            {
              x: marks.map((i) => at(i)[0]),
              y: marks.map((i) => at(i)[1]),
              colour: t.fg,
              symbol: 'none',
              labels: marks.map((i) => MARK[position.board[i] ?? 0] ?? ''),
            },
          ]),
          ...(f > 0
            ? [
                points([
                  {
                    x: trace.actions.map((a) => at(a)[0]),
                    y: trace.actions.map((a) => at(a)[1]),
                    colour: t.fg,
                    symbol: 'none',
                    labels: visits.map((v) => String(v)),
                  },
                ]),
              ]
            : []),
          ...(pick === undefined
            ? []
            : [
                points([
                  {
                    name: 'this simulation',
                    x: [at(pick)[0] + 0.3],
                    y: [at(pick)[1] + 0.3],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: `${MARK[position.toMove + 1]} to move: root visits`,
          x: { limits: [-0.5, 2.5], show: false, splitLine: false },
          y: { limits: [-0.5, 2.5], show: false, splitLine: false },
        },
      )
    },
    [trace, visits, f, chosen, position, t],
  )

  const buildVisits = useCallback(
    (fig: Figure) => {
      const xs = Array.from({ length: f + 1 }, (_, i) => i)
      return cartesian(
        [
          lines(
            trace.actions.map((a, i) => ({
              name: `${NAMES[a]} (exact ${exact.values[exact.actions.indexOf(a)] ?? 0})`,
              x: xs,
              y: xs.map((s) => trace.visits[s]?.[i] ?? 0),
              colour: colours[i % colours.length]!,
              width: 1.8,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'visits of each move',
          x: { label: 'simulations', limits: [0, Math.max(1, trace.visits.length - 1)] },
          y: { label: 'visits', limits: [0, Math.max(5, ...visits) * 1.05] },
        },
      )
    },
    [trace, f, visits, exact, colours],
  )

  const best = visits.length === 0 ? -1 : visits.indexOf(Math.max(...visits))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Monte Carlo tree search on tic-tac-toe"
      caption={`UCT with random rollouts (omai mctsAlgorithm) from a fixed position, one simulation per frame. Each simulation descends the tree by the upper confidence bound $Q + c\\sqrt{\\ln N / n}$, adds one node, plays random moves to the end of the game and adds the result (+1 win, 0 draw, −1 loss, for the player who moved) to every node on its path. Left: the board, each empty cell coloured by its share of the root's visits and labelled with its visit count; the diamond marks the move the current simulation tried. Right: the visits of each move as the simulations accumulate; the legend gives each move's exact value under best play (omai alphaBeta). In "block the column" only the bottom-centre move avoids defeat. In "opposite corners" O loses after a corner reply and draws after an edge reply. A small $c$ commits early and can stay on a move whose first rollouts were lucky; a large $c$ spreads the visits. Play or scrub the search with the player.`}
      controls={
        <>
          <Select
            label="position"
            value={values.position}
            options={POSITIONS.map((p) => ({ value: p.id, label: p.label }))}
            onChange={(v) => set({ position: v })}
          />
          <NumberField
            label="exploration constant $c$"
            value={c}
            onChange={(v) => set({ c: v })}
            min={0}
            max={5}
            step={0.01}
            ladder={[0.5, 1.41, 3]}
          />
          <NumberField
            label="simulations"
            value={simulations}
            onChange={(v) => set({ simulations: v })}
            min={10}
            max={5000}
            step={1}
            integer
            ladder={[100, 500, 2000]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `simulation ${i}`} />
          </div>
        </>
      }
      readouts={[
        ...trace.actions.map((a, i) => ({
          label: `${NAMES[a]}: visits, mean result, exact value`,
          value: `${visits[i] ?? 0}, ${(visits[i] ?? 0) === 0 ? '–' : formatNumber(means[i] ?? 0)}, ${exact.values[exact.actions.indexOf(a)] ?? 0}`,
        })),
        { label: 'most visited move', value: best < 0 || f === 0 ? '–' : (NAMES[trace.actions[best] ?? 0] ?? '') },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart square build={buildBoard} />
        <ResponsiveChart aspect={1.2} build={buildVisits} />
      </div>
    </FigureFrame>
  )
}
