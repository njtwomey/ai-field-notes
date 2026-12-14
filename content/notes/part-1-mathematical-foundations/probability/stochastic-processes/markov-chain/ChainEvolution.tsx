import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import { eigvals } from 'omai-engine/numerics/linalg'
import { stationaryDistribution } from 'omai-engine/stochastic'
import { toFlat } from 'omai-engine/tensor'
import type { DiagramEdge, DiagramSpec, Side } from '@/components/diagram/types'
import { Button } from '@/components/ui/button'

type Matrix = number[][]
type State = '0' | '1' | '2'

const NAMES = ['sunny', 'cloudy', 'rainy']
const SHORT = ['S', 'C', 'R']
/** Where each state sits, and the side its self-loop is drawn on. */
const PLACES: [number, number, Side][] = [
  [0, 0, 'w'],
  [4.4, 0, 'e'],
  [2.2, 3.4, 's'],
]
const STEPS = 30
const TIMES = Array.from({ length: STEPS + 1 }, (_, t) => t)

/** Each row i is set by the probability of staying and the share of the rest that goes to state i + 1 (mod 3). */
type RowSpec = { stay: number; next: number }

const PRESETS: Record<string, RowSpec[]> = {
  weather: [
    { stay: 0.7, next: 2 / 3 },
    { stay: 0.4, next: 0.5 },
    { stay: 0.5, next: 0.4 },
  ],
  cycle: [
    { stay: 0, next: 1 },
    { stay: 0, next: 1 },
    { stay: 0, next: 1 },
  ],
  sticky: [
    { stay: 0.95, next: 0.5 },
    { stay: 0.95, next: 0.5 },
    { stay: 0.95, next: 0.5 },
  ],
}

/** The site palette's colour of categorical slot k, from the theme tokens. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

const START_OPTIONS: { value: State; label: string }[] = NAMES.map((n, i) => ({ value: String(i) as State, label: n }))
const ROWS = [0, 1, 2] as const

function toMatrix(rows: RowSpec[]): Matrix {
  return rows.map(({ stay, next }, i) => {
    const row = [0, 0, 0]
    row[i] = stay
    row[(i + 1) % 3] = (1 - stay) * next
    row[(i + 2) % 3] = (1 - stay) * (1 - next)
    return row
  })
}

/** The stationary distribution π = πP from the engine; null when it is not unique (several closed classes). */
function stationary(P: Matrix): number[] | null {
  try {
    return toFlat(stationaryDistribution(P))
  } catch {
    return null
  }
}

/** The largest modulus among the eigenvalues of P other than the eigenvalue 1. */
function secondEigenvalue(P: Matrix): number {
  const { re, im } = eigvals(P)
  const values = toFlat(re).map((r, i) => ({ r, i: toFlat(im)[i] ?? 0 }))
  // Drop the eigenvalue closest to 1 (a stochastic matrix always has it), then take the largest modulus left.
  let unit = 0
  values.forEach((v, k) => {
    const u = values[unit]
    if (Math.hypot(v.r - 1, v.i) < Math.hypot(u.r - 1, u.i)) unit = k
  })
  return Math.max(...values.filter((_, k) => k !== unit).map((v) => Math.hypot(v.r, v.i)))
}

const pct = (v: number) => v.toFixed(2)

/** A three-state chain with editable rows: the distribution of X_t from a chosen start, against the stationary π. */
export function ChainEvolution() {
  const tk = useTokens()
  const w = PRESETS.weather
  const { values: state, set } = useParams({
    stay0: w[0].stay,
    next0: w[0].next,
    stay1: w[1].stay,
    next1: w[1].next,
    stay2: w[2].stay,
    next2: w[2].next,
    time: 3,
    start: '2' as State,
  })
  const rows = useMemo<RowSpec[]>(
    () => [
      { stay: state.stay0, next: state.next0 },
      { stay: state.stay1, next: state.next1 },
      { stay: state.stay2, next: state.next2 },
    ],
    [state.stay0, state.next0, state.stay1, state.next1, state.stay2, state.next2],
  )
  const setRows = (preset: RowSpec[]) =>
    set({
      stay0: preset[0].stay,
      next0: preset[0].next,
      stay1: preset[1].stay,
      next1: preset[1].next,
      stay2: preset[2].stay,
      next2: preset[2].next,
    })
  const P = useMemo(() => toMatrix(rows), [rows])
  const pi = useMemo(() => stationary(P), [P])
  const lambda2 = secondEigenvalue(P)

  const path = useMemo(() => {
    let d = [0, 0, 0]
    d[Number(state.start)] = 1
    const out = [d]
    for (let t = 0; t < STEPS; t++) {
      d = [0, 1, 2].map((j) => d[0] * P[0][j] + d[1] * P[1][j] + d[2] * P[2][j])
      out.push(d)
    }
    return out
  }, [P, state.start])

  const curves = useMemo((): Curve[] => {
    const out: Curve[] = [0, 1, 2].map((j) => ({
      name: `$P(X_t = \\text{${NAMES[j]}})$`,
      x: TIMES,
      y: path.map((d) => d[j]),
      colour: slotColour(tk, j),
    }))
    if (pi) {
      pi.forEach((v, j) =>
        out.push({
          name: `$\\pi(\\text{${NAMES[j]}})$`,
          x: [0, STEPS],
          y: [v, v],
          colour: slotColour(tk, j),
          dash: 'dashed',
        }),
      )
    }
    return out
  }, [path, pi, tk])

  const t = state.time
  // Each state is shaded by P(X_t = state), in the colour of its line; arrows carry the transition probabilities.
  const diagram = useMemo((): DiagramSpec => {
    const edges: DiagramEdge[] = []
    P.forEach((row, i) =>
      row.forEach((p, j) => {
        if (p <= 0.005) return
        const from = i === j ? `${i}:${PLACES[i][2]}` : String(i)
        edges.push({
          from,
          to: String(j),
          route: 'curve',
          bend: 0.55,
          // Each arrow of a pair bows to its own side; its label goes on the outside of the bow.
          labelSide: 'right',
          label: `$${pct(p)}$`,
          tone: 'neutral',
        })
      }),
    )
    return {
      unit: 44,
      nodes: PLACES.map(([x, y], i) => ({
        id: String(i),
        x,
        y,
        shape: 'circle',
        w: 1.2,
        h: 1.2,
        tone: i,
        shade: path[t][i],
        label: `${SHORT[i]}\n$${pct(path[t][i])}$`,
      })),
      edges,
    }
  }, [P, path, t])

  const tv = pi ? 0.5 * path[STEPS].reduce((s, v, j) => s + Math.abs(v - pi[j]), 0) : NaN

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: '$t$', limits: [0, STEPS] },
        y: { label: 'probability', limits: [0, 1] },
      }),
    [curves],
  )
  const rowField = (i: 0 | 1 | 2, kind: 'stay' | 'next') => {
    return (
      <NumberField
        key={`${kind}${i}`}
        label={kind === 'stay' ? `${NAMES[i]}: stay` : `${NAMES[i]}: share to ${NAMES[(i + 1) % 3]}`}
        value={rows[i][kind]}
        onChange={(v) => setRows(rows.map((r, j) => (j === i ? { ...r, [kind]: v } : r)))}
        min={0}
        max={1}
        step={0.05}
      />
    )
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A three-state chain approaching its stationary distribution"
      caption="States sunny (S), cloudy (C) and rainy (R). Each row of $P$ is set by the probability of staying and the share of the remainder that moves on to the next state (S → C → R → S). The graph shows the chain at time $t$: arrows carry the transition probabilities, self-loops included, and each state is shaded by $P(X_t = \text{state})$. Solid lines are $P(X_t = \text{state})$ from the chosen start; dashed lines are the stationary $\pi$. The distance shrinks like $|\lambda_2|^t$. Step $t$ with the arrows or drag the red vertical line on the chart. The cycle preset is periodic and never settles; the sticky preset settles slowly."
      controls={
        <>
          <div className="flex w-full flex-wrap items-center gap-2">
            <span className="text-sm text-muted-foreground">preset</span>
            {Object.keys(PRESETS).map((name) => (
              <Button key={name} variant="outline" size="sm" onClick={() => setRows(PRESETS[name])}>
                {name}
              </Button>
            ))}
          </div>
          {ROWS.flatMap((i) => [rowField(i, 'stay'), rowField(i, 'next')])}
          <NumberField
            label="time $t$"
            value={state.time}
            onChange={(v) => set({ time: v })}
            min={0}
            max={STEPS}
            step={1}
            integer
          />
          <Choice label="start state" value={state.start} options={START_OPTIONS} onChange={(v) => set({ start: v })} />
        </>
      }
      readouts={[
        { label: '$\\pi$', value: pi ? `(${pi.map(pct).join(', ')})` : 'not unique' },
        { label: '$|\\lambda_2|$', value: formatNumber(lambda2) },
        { label: `total variation at $t$ = ${STEPS}`, value: Number.isNaN(tv) ? '—' : formatNumber(tv) },
      ]}
    >
      <div className="grid items-center gap-4 md:grid-cols-2">
        <Diagram
          spec={diagram}
          ariaLabel="Transition graph of the chain, each state shaded by its probability at time t"
        />
        <ResponsiveChart
          aspect={1.35}
          build={build}
          overlay={
            <DraggableLine
              colour={tk.tab7}
              axis="x"
              value={t}
              onChange={(v) => set({ time: v })}
              min={0}
              max={STEPS}
              step={1}
              label="$t$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
