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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gruCell, messagePassing } from 'omai-engine/nn'
import { add, matmul, mul, tensor, toArray, type Value } from 'omai-engine/tensor'
import { type Arrow, arrowLayers, bareChart, segmentsCurve, slotColour } from '../../_shared/graph-drawing'

// A three-atom fragment O–C–N: C is node 0, O node 1, N node 2. Bonds C–O and C–N have a bond order b of 1 or 2.
const ATOMS = ['C', 'O', 'N']
const POS: [number, number][] = [
  [0, 0],
  [-1.3, 0.75],
  [1.3, 0.75],
]
const H0 = [
  [1, 0],
  [0, 1],
  [0.5, -0.5],
]
// Edge-conditioned message matrix A(b) = Θ0 + b Θ1, stored transposed because node states are rows.
const THETA0_T = tensor([
  [0.5, 0],
  [0, 0.5],
])
const THETA1_T = tensor([
  [0, 0.5],
  [-0.5, 0],
])
// A GRU with every weight matrix the identity and no biases (gates in PyTorch's order r, z, n, stacked as rows).
const EYE3 = tensor([
  [1, 0],
  [0, 1],
  [1, 0],
  [0, 1],
  [1, 0],
  [0, 1],
])
const GRU_PARAMS = { weightIh: EYE3, weightHh: EYE3 }

/** The message A(b) h_u on each edge, as rows, for edges whose bond orders b are given in order. */
const messageFor = (bonds: readonly number[]) => {
  const b = tensor(bonds.map((v) => [v]))
  return (source: Value): Value => add(matmul(source, THETA0_T), mul(b, matmul(source, THETA1_T)))
}

type Bond = 1 | 2
type Update = 'gru' | 'add'

/** The update: the GRU cell with input m_v and hidden state h_v, or the plain sum h_v + m_v. */
const updateWith = (update: Update, h: Value, m: Value): Value =>
  update === 'gru' ? gruCell(m, h, GRU_PARAMS) : add(h, m)
const BOND_OPTIONS: { value: Bond; label: string }[] = [
  { value: 1, label: 'single' },
  { value: 2, label: 'double' },
]
const UPDATES: { value: Update; label: string }[] = [
  { value: 'gru', label: 'GRU cell (gated)' },
  { value: 'add', label: '$h + m$ (no gate)' },
]
const FRAGMENT_RANGE = { x: [-1.8, 1.8] as [number, number], y: [-0.6, 1.4] as [number, number] }
const BOX: [number, number][] = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, 1],
  [-1, -1],
]
const fmt = (v: number[]) => `(${formatNumber(v[0])}, ${formatNumber(v[1])})`

/** Offsets for drawing a bond as one line or two parallel lines. */
function bondSegments(a: [number, number], b: [number, number], order: Bond) {
  if (order === 1) return [{ from: a, to: b }]
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]]
  const len = Math.hypot(dx, dy)
  const [nx, ny] = [(-dy / len) * 0.06, (dx / len) * 0.06]
  return [-1, 1].map((s) => ({
    from: [a[0] + s * nx, a[1] + s * ny] as [number, number],
    to: [b[0] + s * nx, b[1] + s * ny] as [number, number],
  }))
}

/** Edge-conditioned messages on a three-atom fragment, and a GRU update against a plain sum over many rounds. */
export function GatedEdgeUpdate() {
  const { values: state, set } = useParams({ co: 2 as Bond, cn: 1 as Bond, update: 'gru' as Update, rounds: 8 })
  const tk = useTokens()
  const pb = usePlayback(state.rounds + 1, { fps: 60 })
  const { pause, seek } = pb
  const key = `${state.co}-${state.cn}-${state.update}-${state.rounds}`
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const t = Math.min(pb.frame, state.rounds)

  // The trace up front: states h^(t) for t = 0..T and the messages each atom receives in round t + 1.
  const trace = useMemo(() => {
    // The bonds C–O and C–N, each listed once each way, as an edge index [2, E] with the bond order of each edge.
    const edgeIndex = [
      [0, 1, 0, 2],
      [1, 0, 2, 0],
    ]
    const message = messageFor([state.co, state.co, state.cn, state.cn])
    const states: number[][][] = [H0]
    let h: Value = tensor(H0)
    for (let k = 0; k < state.rounds; k++) {
      h = updateWith(state.update, h, messagePassing(h, edgeIndex, { message }))
      states.push(toArray(h) as number[][])
    }
    // Each message into C at every round, one per neighbour, read from the state before the round.
    const into = states.map((s) =>
      [1, 2].map((u) => {
        const b = u === 1 ? state.co : state.cn
        const one = messagePassing(s, [[u], [0]], { message: messageFor([b]) })
        return (toArray(one) as number[][])[0]
      }),
    )
    return { states, into }
  }, [state.co, state.cn, state.update, state.rounds])

  const now = trace.states[t]
  const [mO, mN] = trace.into[t]
  const mC: [number, number] = [mO[0] + mN[0], mO[1] + mN[1]]
  const largest = Math.max(...now.flat().map(Math.abs))

  const buildFragment = useCallback(
    (fig: Figure) =>
      bareChart(
        fig,
        [
          lines([
            {
              name: 'bonds',
              ...segmentsCurve([...bondSegments(POS[0], POS[1], state.co), ...bondSegments(POS[0], POS[2], state.cn)]),
              colour: tk.muted,
              width: 2,
            },
          ]),
          points(
            ATOMS.map((a, i) => ({
              name: a,
              x: [POS[i][0]],
              y: [POS[i][1]],
              colour: slotColour(tk, i),
              size: 18,
              labels: [`${a} ${fmt(now[i])}`],
              labelColour: tk.fg,
            })),
          ),
        ],
        FRAGMENT_RANGE,
        { title: 'O–C–N fragment', legend: true },
      ),
    [state.co, state.cn, now, tk],
  )
  const buildStates = useCallback(
    (fig: Figure) => {
      const arrows: Arrow[] = [
        { from: [0, 0], to: [mO[0], mO[1]], label: 'from O', colour: tk.tab1, labelAt: 'end' },
        { from: [0, 0], to: [mN[0], mN[1]], label: 'from N', colour: tk.tab2, labelAt: 'end' },
        { from: [0, 0], to: mC, label: '$m_C$', colour: tk.fg, labelAt: 'end' },
      ]
      return cartesian(
        [
          lines([
            {
              name: 'square $|h| \\leq 1$',
              x: BOX.map((p) => p[0]),
              y: BOX.map((p) => p[1]),
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
            },
            ...ATOMS.map((a, i) => ({
              name: `${a} trajectory`,
              x: trace.states.slice(0, t + 1).map((s) => s[i][0]),
              y: trace.states.slice(0, t + 1).map((s) => s[i][1]),
              colour: slotColour(tk, i),
              markers: true,
              width: 1.5,
            })),
          ]),
          points([{ name: 'states now', x: now.map((s) => s[0]), y: now.map((s) => s[1]), colour: tk.fg, size: 9 }]),
          ...arrowLayers(arrows, tk.fg),
        ],
        {
          figure: fig,
          title: 'states over rounds',
          aspect: 'equal',
          x: { label: 'state 1', limits: [-2.5, 2.5] },
          y: { label: 'state 2', limits: [-2.5, 2.5] },
        },
      )
    },
    [trace, t, now, mO, mN, mC, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Edge-conditioned messages and a gated update"
      playback={pb}
      controls={
        <>
          <Select label="bond C–O" value={state.co} options={BOND_OPTIONS} onChange={(v) => set({ co: v })} />
          <Select label="bond C–N" value={state.cn} options={BOND_OPTIONS} onChange={(v) => set({ cn: v })} />
          <Select label="update" value={state.update} options={UPDATES} onChange={(v) => set({ update: v })} />
          <NumberField
            label="rounds $T$"
            value={state.rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={40}
            step={1}
            integer
            ladder={[4, 8, 20]}
          />
          <div className="w-full">
            <Player controller={pb} stamp={(v) => `after round ${v}`} />
          </div>
        </>
      }
      caption={`Left: an O–C–N fragment whose two bonds can be single ($b = 1$) or double ($b = 2$); each atom shows its state $h$ after round ${t}. Each message is $A(b)\\, h_u$ with $A(b) = \\Theta_0 + b\\, \\Theta_1$, so changing a bond changes the matrix that carries the neighbour's state. Right: the two-dimensional states over the rounds, one trajectory per atom; the arrows are the messages C receives in the next round and their sum $m_C$. The GRU update makes each new state a convex combination of the old state and a tanh, so states that start in the dashed square stay there for any number of rounds; the update $h + m$ has no gate and, with these matrices, its states grow geometrically and leave the plot within a few rounds.`}
      readouts={[
        { label: '$m_C$, sum of messages into C', value: fmt(mC) },
        { label: '$h_C$', value: fmt(now[0]) },
        { label: 'largest |entry| of any state', value: formatNumber(largest) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart className="min-w-0" aspect={282 / 280} narrowAspect={352 / 280} build={buildFragment} />
        <ResponsiveChart className="min-w-0" aspect={422 / 280} narrowAspect={352 / 280} build={buildStates} />
      </div>
    </FigureFrame>
  )
}
