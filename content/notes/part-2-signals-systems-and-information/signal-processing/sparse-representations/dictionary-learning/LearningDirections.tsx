import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, type Layer, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { directionData, HIDDEN, learnDirections, worstAngle } from './directions'

const REACH = 1.45
const NAMES = ['atom 1', 'atom 2', 'atom 3', 'atom 4', 'atom 5']

type Update = 'ksvd' | 'mod'
type Init = 'signals' | 'directions'
const UPDATES: { value: Update; label: string }[] = [
  { value: 'ksvd', label: 'K-SVD' },
  { value: 'mod', label: 'method of optimal directions' },
]
const INITS: { value: Init; label: string }[] = [
  { value: 'signals', label: '$k$ training signals' },
  { value: 'directions', label: '$k$ random directions' },
]

/** The palette slot of atom j. */
const slot = (tk: Tokens, j: number): string => [tk.tab0, tk.tab1, tk.tab2, tk.tab3, tk.tab4][j] ?? tk.fg

type Segment = { from: readonly [number, number]; to: readonly [number, number] }

/** Segments as one curve, broken between them by NaN. */
const joined = (segments: readonly Segment[]) => ({
  x: segments.flatMap((s) => [s.from[0], s.to[0], s.to[0]]),
  y: segments.flatMap((s) => [s.from[1], s.to[1], Number.NaN]),
})

/** The hidden directions, as dashed lines through the origin. */
const HIDDEN_LINES = joined(
  HIDDEN.map((a) => ({
    from: [-REACH * Math.cos(a), -REACH * Math.sin(a)] as const,
    to: [REACH * Math.cos(a), REACH * Math.sin(a)] as const,
  })),
)

export function LearningDirections() {
  const tk = useTokens()
  const { values, set } = useParams({
    update: 'ksvd' as Update,
    init: 'signals' as Init,
    k: 3,
    noise: 0.05,
    start: 1,
  })
  const { update, init, k, noise, start } = values

  const Y = useMemo(() => directionData(noise), [noise])
  const rounds = useMemo(() => learnDirections(Y, k, update, init, start), [Y, k, update, init, start])

  const key = `${update}|${init}|${k}|${noise}|${start}`
  const playback = usePlayback(rounds.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const step = Math.min(playback.frame, rounds.length - 1)
  const round = rounds[step]

  const view = useMemo(() => {
    const { D, X } = round
    const n = Y[0].length
    const group: number[] = []
    const fit: Segment[] = []
    for (let i = 0; i < n; i++) {
      let j = X.findIndex((row) => row[i] !== 0)
      if (j < 0) j = 0
      group.push(j)
      const c = X[j][i]
      fit.push({ from: [Y[0][i], Y[1][i]], to: [c * D[0][j], c * D[1][j]] })
    }
    const atomLines = D[0].map((_, j) => ({
      from: [-REACH * D[0][j], -REACH * D[1][j]] as const,
      to: [REACH * D[0][j], REACH * D[1][j]] as const,
    }))
    const arrows = D[0].map((_, j) => ({ j, to: [D[0][j], D[1][j]] as const }))
    return { group, fit: joined(fit), atomLines, arrows }
  }, [round, Y])

  const curve = useMemo(
    () => ({ x: rounds.map((_, t) => t), y: rounds.map((r) => Math.max(r.objective, 1e-6)) }),
    [rounds],
  )

  const buildPlane = useCallback(
    (fig: Figure) => {
      const atoms: Layer[] = view.arrows.flatMap(({ j, to }) => [
        vectorField([{ from: [0, 0], to, magnitude: 1 }], { colour: slot(tk, j), width: 2, head: 8 }),
        points([
          {
            x: [to[0]],
            y: [to[1]],
            labels: [`$d_{${j + 1}}$`],
            symbol: 'none',
            labelOffset: [4, -8],
            labelColour: slot(tk, j),
          },
        ]),
      ])
      const signals = NAMES.slice(0, k).map((name, j) => {
        const idx = view.group.flatMap((g, i) => (g === j ? [i] : []))
        return points([{ name, x: idx.map((i) => Y[0][i]), y: idx.map((i) => Y[1][i]), colour: slot(tk, j), size: 6 }])
      })
      return cartesian(
        [
          lines([
            { name: 'hidden directions', ...HIDDEN_LINES, colour: tk.muted, width: 1, dash: 'dashed' },
            { name: 'error $y - x d$', ...view.fit, colour: tk.muted, width: 0.75 },
            ...view.atomLines.map((line, j) => ({ name: NAMES[j], ...joined([line]), colour: slot(tk, j), width: 1 })),
          ]),
          ...signals,
          ...atoms,
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$y_1$', limits: [-1.5, 1.5] },
          y: { label: '$y_2$', limits: [-1.5, 1.5] },
        },
      )
    },
    [view, Y, k, tk],
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'objective', x: curve.x, y: curve.y, colour: tk.tab0, markers: true }]),
          points([{ name: 'this round', x: [step], y: [curve.y[step]], colour: tk.fg, size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'round', limits: [0, Math.max(rounds.length - 1, 1)] },
          y: { label: '$\\frac{1}{2}\\|Y - DX\\|^2$', scale: 'log' },
        },
      ),
    [curve, step, rounds, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning three directions from points"
      caption="Each point is a multiple of one of three hidden unit vectors (dashed) plus noise, so one atom per signal ($s = 1$) can represent it. Round 0 codes the points over the initial dictionary; each later round recodes every point by its best atom (the colour) and then moves the atoms. The thin grey segments join each point to its approximation $x d_j$; the objective is half the sum of their squared lengths. Like k-means, the fit alternates assignment and update, but an atom is a line through the origin, not a centre, and a point can sit on either side. Some starts end in a local minimum: with K-SVD, start seed 8 leaves two atoms on one line and one line without an atom; the method of optimal directions escapes it from the same start. With $k = 2$ one atom must serve two lines; with $k = 4$ or 5 the spare atoms split a line's points between them."
      playback={playback}
      controls={
        <>
          <Select
            width="auto"
            label="dictionary update"
            value={update}
            onChange={(v) => set({ update: v })}
            options={UPDATES}
          />
          <Select width="auto" label="start from" value={init} onChange={(v) => set({ init: v })} options={INITS} />
          <NumberField label="atoms $k$" value={k} onChange={(v) => set({ k: v })} min={2} max={5} integer />
          <NumberField
            label="noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.3}
            step={0.01}
            ladder={[0, 0.05, 0.15]}
          />
          <NumberField
            label="start seed"
            value={start}
            onChange={(v) => set({ start: v })}
            min={1}
            max={9999}
            integer
          />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(t) => (t === 0 ? 'initial dictionary' : `round ${t} of ${rounds.length - 1}`)}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'objective $\\frac{1}{2}\\|Y - DX\\|^2$', value: formatNumber(round.objective) },
        { label: 'largest angle to a hidden direction', value: `${worstAngle(round.D).toFixed(1)}°` },
        { label: 'atoms replaced this round', value: String(round.replaced) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <div className="min-w-0">
          <ResponsiveChart square build={buildPlane} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={0.96} narrowAspect={1.4} build={buildObjective} />
        </div>
      </div>
    </FigureFrame>
  )
}
