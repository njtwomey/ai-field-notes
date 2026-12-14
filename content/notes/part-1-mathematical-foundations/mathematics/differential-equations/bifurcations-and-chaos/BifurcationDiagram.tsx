import { useCallback, useEffect, useMemo, useRef } from 'react'
import { histogram2d } from 'omai-engine/stats'
import { toArray } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import palette from '@design/palette.json'
import {
  alongAxis,
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  bifurcationSweep,
  cobweb,
  logisticMap,
  lyapunovCurve,
  lyapunovExponent,
  orbit,
  sineMap,
  tentMap,
  type ScalarMap,
} from './scalar-maps'

const fmt = (v: number) => formatNumber(v)

type Family = { label: string; make: (r: number) => ScalarMap; range: [number, number]; initial: number }

const FAMILIES = {
  logistic: { label: 'logistic $r \\cdot x(1 - x)$', make: logisticMap, range: [2.5, 4], initial: 3.56 },
  sine: { label: 'sine $r \\cdot \\sin(\\pi x)$', make: sineMap, range: [0.6, 1], initial: 0.87 },
  tent: { label: 'tent $\\mu \\cdot \\min(x, 1 - x)$', make: tentMap, range: [1, 2], initial: 1.5 },
} satisfies Record<string, Family>
type FamilyName = keyof typeof FAMILIES

const NR = 300
const NX = 200
const COBWEB_N = 200
const SWEEP = 301
const FPS = 30

export function BifurcationDiagram() {
  const tk = useTokens()
  const { values, set } = useParams({ family: 'logistic' as FamilyName, r: FAMILIES.logistic.initial, x0: 0.2 })
  const which = values.family
  const family: Family = FAMILIES[which]
  const { r, x0 } = values
  const setR = useCallback((v: number) => set({ r: v }), [set])
  const web = usePlayback(COBWEB_N + 1, { fps: FPS })
  const n = web.frame

  const rs = useMemo(
    () =>
      Array.from({ length: NR }, (_, i) => family.range[0] + ((family.range[1] - family.range[0]) * (i + 0.5)) / NR),
    [family],
  )

  const diagram = useMemo(() => {
    const d = bifurcationSweep(family.make, rs, { x0: 0.2345, transient: 400, keep: 300 })
    // Visits per (state bin, parameter bin): each r in rs is the centre of one of NR bins over the family's range.
    const counts = toArray(
      histogram2d(d.x, d.r, { bins: [NX, NR], range: [[0, 1], family.range] }).counts,
    ) as number[][]
    const z = counts.map((row) => row.map((c) => Math.log1p(c)))
    const y = Array.from({ length: NX }, (_, i) => (i + 0.5) / NX)
    return { x: rs, y, z }
  }, [family, rs])

  const lyap = useMemo(() => lyapunovCurve(family.make, rs, { x0: 0.2345, keep: 600 }), [family, rs])
  const map = useMemo(() => family.make(r), [family, r])

  const cob = useMemo(() => cobweb(map, x0, COBWEB_N), [map, x0])

  const lambda = useMemo(() => lyapunovExponent(map, 0.2345, { keep: 5000 }), [map])
  const late = useMemo(() => orbit(map, x0, 8, 2000), [map, x0])

  const graph = useMemo(() => {
    const xs = Array.from({ length: 201 }, (_, i) => i / 200)
    return { x: xs, y: xs.map(map.f) }
  }, [map])

  const shown = Math.min(cob.x.length, 2 * n + 1)
  const xn = cob.x[shown - 1]

  // The sweep player and r move together: playing or scrubbing it sets r, and a new r (from its field or a handle)
  // moves the player to the nearest of its SWEEP frames. `synced` is the frame last matched to r.
  const sweep = usePlayback(SWEEP, { fps: FPS })
  const sweepR = useCallback(
    (k: number) => family.range[0] + ((family.range[1] - family.range[0]) * k) / (SWEEP - 1),
    [family],
  )
  const sweepAt = Math.round(((r - family.range[0]) / (family.range[1] - family.range[0])) * (SWEEP - 1))
  const synced = useRef(0)
  const { seek } = sweep
  useEffect(() => {
    if (sweep.frame === synced.current) return
    synced.current = sweep.frame
    setR(sweepR(sweep.frame))
  }, [sweep.frame, setR, sweepR])
  useEffect(() => {
    if (sweepAt === synced.current) return
    synced.current = sweepAt
    seek(sweepAt)
  }, [sweepAt, seek])

  const buildDiagram = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(diagram.z, {
            x: diagram.x,
            y: diagram.y,
            ramp: palette.sequential,
            colourBar: false,
            label: 'log(1 + visits)',
          }),
        ],
        {
          figure: fig,
          x: { label: 'parameter $r$', limits: family.range },
          y: { label: 'long-term state $x$', limits: [0, 1] },
        },
      ),
    [diagram, family],
  )
  const buildLyapunov = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\lambda(r)$', x: rs, y: lyap, colour: tk.tab1 },
            { name: 'zero', x: [rs[0], rs[rs.length - 1]], y: [0, 0], colour: tk.muted },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'parameter $r$', limits: family.range },
          y: { label: 'Lyapunov exponent $\\lambda$', limits: [-2, 1] },
        },
      ),
    [rs, lyap, family, tk],
  )
  const buildCobweb = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$f$', x: graph.x, y: graph.y, colour: tk.tab0 },
            { name: '$y = x$', x: [0, 1], y: [0, 1], colour: tk.muted },
            { name: 'cobweb', x: cob.x.slice(0, shown), y: cob.y.slice(0, shown), colour: tk.tab2 },
          ]),
          points([{ name: '$x_n$', x: [xn], y: [xn], colour: tk.fg }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_n$', limits: [0, 1] },
          y: { label: '$x_{n+1} = f(x_n)$', limits: [0, 1] },
        },
      ),
    [graph, cob, shown, xn, tk],
  )
  const rLine = (
    <DraggableLine
      colour={tk.tab3}
      axis="x"
      value={r}
      onChange={setR}
      min={family.range[0]}
      max={family.range[1]}
      step={0.001}
      label="$r$"
    />
  )

  return (
    <FigureFrame
      title="Bifurcation diagram and cobweb analysis"
      purpose="Long-run orbit of a 1D map as its parameter r varies: period-doubling route to chaos, periodic windows, and the Lyapunov exponent λ(r). Positive λ indicates deterministic chaos."
      width="fill"
      height="auto"
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="map"
              value={which}
              options={(Object.keys(FAMILIES) as FamilyName[]).map((k) => ({ value: k, label: FAMILIES[k].label }))}
              onChange={(k) => set({ family: k, r: FAMILIES[k].initial })}
            />
            <NumberField
              label="parameter $r$"
              value={r}
              onChange={setR}
              min={family.range[0]}
              max={family.range[1]}
              step={0.001}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">Parameter sweep</span>
            <Player controller={sweep} stamp={(k) => `$r$ = ${sweepR(k).toFixed(3)}`} />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">Cobweb steps</span>
            <Player controller={web} stamp={(k) => `$n$ = ${k}`} />
          </div>
        </div>
      }
      readouts={[
        { label: 'Lyapunov exponent $\\lambda(r)$', value: fmt(lambda) },
        { label: 'current state $x_n$', value: `n = ${Math.floor((shown - 1) / 2)}: ${fmt(xn)}` },
        { label: 'late orbit cycle', value: Array.from(late, (v) => v.toFixed(3)).join(', ') },
      ]}
      caption="Left: the attractor for each parameter value $r$ (log visit counts of 300 iterates after 400 discarded transients), with the Lyapunov exponent $\lambda(r)$ below. Drag the vertical handle or play the parameter sweep to change $r$. Right: the 1D map $y = f(x)$, the line $y = x$ and the cobweb trajectory from the initial point $x_0$ (drag it along the axis). Play the cobweb steps to draw it one iterate at a time: the vertical jump is $x_{n+1} = f(x_n)$, and the horizontal line to $y = x$ transfers the output as the next input."
    >
      <div className="grid items-start gap-4 md:grid-cols-[1.6fr_1fr]">
        <div className="flex flex-col gap-1">
          <ResponsiveChart aspect={1.45} build={buildDiagram} overlay={rLine} />
          <ResponsiveChart aspect={3.4} build={buildLyapunov} overlay={rLine} />
        </div>
        <ResponsiveChart
          square
          build={buildCobweb}
          overlay={
            <DraggablePoints
              points={[[x0, 0]]}
              onChange={(next) => {
                const p = next[0]
                if (p !== undefined) set({ x0: p[0] })
              }}
              constrain={chain(alongAxis('x', 0), inBox([0, 1], [0, 1]))}
              colour="var(--wb-fg, #0a0a0a)"
              labels={['x₀']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
