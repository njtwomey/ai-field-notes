import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons, referenceLines, vectorField, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  Tex,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { castFan, rayOffsets, worldById } from '../_shared/world'
import { traceRay, type DdaTrace } from './dda'

const WORLD = worldById('pillar')
const DEG = Math.PI / 180
/** The screen of the worked example: 320 pixels wide, a 60° field of view, so f = 160 / tan 30° ≈ 277 pixels. */
const SCREEN_W = 320
const SCREEN_H = 200
const FOV = 60 * DEG
const FOCAL = SCREEN_W / 2 / Math.tan(FOV / 2)
/** The view panel draws 40 slices, each 8 pixels wide. */
const COLUMNS = 40
const OFFSETS = rayOffsets(COLUMNS, FOV)

const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : '∞')
const cellName = ([cx, cy]: readonly [number, number]) => `(${cx}, ${cy})`
const square = (cx: number, cy: number): [number, number][] => [
  [cx, cy],
  [cx + 1, cy],
  [cx + 1, cy + 1],
  [cx, cy + 1],
]

/** Mix a hex colour towards black by `amount` (0 keeps it, 1 is black). */
function darken(hex: string, amount: number): string {
  const n = parseInt(hex.slice(1, 7), 16)
  const part = (v: number) =>
    Math.round(v * (1 - amount))
      .toString(16)
      .padStart(2, '0')
  return `#${part((n >> 16) & 255)}${part((n >> 8) & 255)}${part(n & 255)}`
}

/** One column's wall slice as a rectangle from −h to h, centred at x and w wide. */
const slice = (x: number, h: number, w: number): [number, number][] => [
  [x - w / 2, -h],
  [x + w / 2, -h],
  [x + w / 2, h],
  [x - w / 2, h],
]

/** What frame k of the trace shows: before any step (k = 0) or just after step k. */
function frameAt(tr: DdaTrace, k: number) {
  const step = k > 0 ? tr.steps[k - 1] : undefined
  const before = k > 1 ? tr.steps[k - 2] : undefined
  return {
    step,
    t: step?.t ?? 0,
    cell: step?.cell ?? tr.cell,
    nextX: step?.nextX ?? tr.nextX,
    nextY: step?.nextY ?? tr.nextY,
    prevX: before?.nextX ?? tr.nextX,
    prevY: before?.nextY ?? tr.nextY,
    hit: step !== undefined && step.material !== 0,
  }
}

function describe(tr: DdaTrace, k: number): string {
  if (tr.inWall)
    return 'The camera stands inside a wall cell, so there is nothing to trace: drag it into an empty cell.'
  const f = frameAt(tr, k)
  if (!f.step)
    return `Step 0: the camera is in cell ${cellName(tr.cell)}. Along the ray, the first vertical grid line is $t_x = ${fmt(tr.nextX)}$ away and the first horizontal one $t_y = ${fmt(tr.nextY)}$ away.`
  const s = f.step
  const vertical = s.crossed === 'vertical'
  const compare = vertical
    ? `$t_x = ${fmt(f.prevX)} < t_y = ${fmt(f.prevY)}$`
    : `$t_y = ${fmt(f.prevY)} \\le t_x = ${fmt(f.prevX)}$`
  const line = vertical ? `vertical line $x = ${s.line}$` : `horizontal line $y = ${s.line}$`
  const grow = vertical
    ? `$t_x$ grows by $\\delta_x = ${fmt(tr.deltaX)}$ to ${fmt(s.nextX)}`
    : `$t_y$ grows by $\\delta_y = ${fmt(tr.deltaY)}$ to ${fmt(s.nextY)}`
  const end = s.material !== 0 ? `, a wall: the ray stops at $t = ${fmt(s.t)}$.` : `; ${grow}.`
  return `Step ${k}: ${compare}, so the ray crosses the ${line} at $t = ${fmt(s.t)}$ and enters cell ${cellName(s.cell)}${end}`
}

/** One ray traced through a grid map by the digital differential analyser, step by step, with the view it renders. */
export function DdaWalkthrough() {
  const tk = useTokens()
  const { values: state, set } = useParams({ x: 1.5, y: 1.5, heading: 45, offset: -15, fan: false as boolean })

  const angle = (state.heading + state.offset) * DEG
  const tr = useMemo(() => traceRay(WORLD, state.x, state.y, angle), [state.x, state.y, angle])
  const count = tr.steps.length + 1
  const playback = usePlayback(count, { fps: 60 })
  const k = Math.min(playback.frame, count - 1)
  const f = frameAt(tr, k)
  const last = tr.steps.at(-1)

  const map = useMemo(() => {
    const walls: [number, number][][] = []
    for (let cy = 0; cy < WORLD.height; cy++)
      for (let cx = 0; cx < WORLD.width; cx++) if (WORLD.cells[cy * WORLD.width + cx] !== 0) walls.push(square(cx, cy))
    // The grid lines as one curve, broken between lines.
    const gx: number[] = []
    const gy: number[] = []
    for (let i = 0; i <= WORLD.width; i++) (gx.push(i, i, NaN), gy.push(0, WORLD.height, NaN))
    for (let j = 0; j <= WORLD.height; j++) (gx.push(0, WORLD.width, NaN), gy.push(j, j, NaN))
    return { walls, grid: { x: gx, y: gy } }
  }, [])

  // The whole ray, the crossings and the fan depend on the pose only; the frame picks how much of them to show.
  const ray = useMemo(() => {
    const end = tr.steps.at(-1)?.t ?? 0
    const point = (t: number) => [tr.x + t * tr.dx, tr.y + t * tr.dy]
    const crossings = tr.steps.map((s) => ({ crossed: s.crossed, p: point(s.t) }))
    return { full: { x: [tr.x, point(end)[0]], y: [tr.y, point(end)[1]] }, crossings }
  }, [tr])

  const shown = useMemo(() => {
    const now = frameAt(tr, k)
    const point = (t: number): [number, number] => [tr.x + t * tr.dx, tr.y + t * tr.dy]
    const before = ray.crossings.slice(0, k)
    const pick = (kind: 'vertical' | 'horizontal') => {
      const ps = before.filter((c) => c.crossed === kind)
      return { x: ps.map((c) => c.p[0]), y: ps.map((c) => c.p[1]) }
    }
    const end = point(now.t)
    const candidates = now.hit || tr.inWall ? null : { vertical: point(now.nextX), horizontal: point(now.nextY) }
    return {
      travelled: { x: [tr.x, end[0]], y: [tr.y, end[1]] },
      end,
      vertical: pick('vertical'),
      horizontal: pick('horizontal'),
      candidates,
      cell: square(...now.cell),
    }
  }, [ray, tr, k])

  const view = useMemo(() => {
    const heading = state.heading * DEG
    const hits = castFan(WORLD, { x: state.x, y: state.y, theta: heading }, OFFSETS)
    const faces = {
      vertical: { x: [] as number[], h: [] as number[] },
      horizontal: { x: [] as number[], h: [] as number[] },
    }
    const rays = { x: [] as number[], y: [] as number[] }
    hits.forEach((hit, i) => {
      const p = hit.distance * Math.cos(OFFSETS[i])
      const face = hit.side === 0 ? faces.vertical : faces.horizontal
      face.x.push(((i + 0.5) * SCREEN_W) / COLUMNS)
      face.h.push(FOCAL / p / 2)
      rays.x.push(state.x, hit.x, NaN)
      rays.y.push(state.y, hit.y, NaN)
    })
    return {
      rays,
      vertical: faces.vertical,
      horizontal: faces.horizontal,
      heading: {
        from: [state.x, state.y] as [number, number],
        to: [state.x + Math.cos(heading), state.y + Math.sin(heading)] as [number, number],
      },
    }
  }, [state.x, state.y, state.heading])

  // The ray's place on the screen: c = tan α / tan(φ / 2) in (−1, 1), so pixel (W / 2)(1 + c).
  const column = (SCREEN_W / 2) * (1 + Math.tan(state.offset * DEG) / Math.tan(FOV / 2))
  const perp = last && last.material !== 0 ? last.t * Math.cos(state.offset * DEG) : NaN

  const buildMap = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { x: map.grid.x, y: map.grid.y, colour: tk.muted, width: 0.75, opacity: 0.7 },
        ...(state.fan ? [{ x: view.rays.x, y: view.rays.y, colour: tk.muted, width: 1, opacity: 0.7 }] : []),
        { x: ray.full.x, y: ray.full.y, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
        { name: 'ray', x: shown.travelled.x, y: shown.travelled.y, colour: tk.tab0, width: 2 },
      ]
      const marks = [
        { name: 'vertical-line crossings', x: shown.vertical.x, y: shown.vertical.y, colour: tk.tab1, size: 7 },
        {
          name: 'horizontal-line crossings',
          x: shown.horizontal.x,
          y: shown.horizontal.y,
          colour: tk.tab2,
          size: 7,
          symbol: 'rect',
        },
        ...(shown.candidates
          ? [
              {
                name: 'next vertical-line crossing',
                x: [shown.candidates.vertical[0]],
                y: [shown.candidates.vertical[1]],
                colour: tk.tab1,
                size: 12,
                symbol: 'diamond',
              },
              {
                name: 'next horizontal-line crossing',
                x: [shown.candidates.horizontal[0]],
                y: [shown.candidates.horizontal[1]],
                colour: tk.tab2,
                size: 12,
                symbol: 'diamond',
              },
            ]
          : []),
        ...(f.hit
          ? [{ name: 'hit', x: [shown.end[0]], y: [shown.end[1]], colour: tk.fg, size: 12, symbol: 'cross' }]
          : []),
      ]
      return cartesian(
        [
          polygons(map.walls.map((points) => ({ points, colour: tk.muted, opacity: 0.6, edges: false }))),
          polygons([{ points: shown.cell, colour: tk.tab0, opacity: 0.25, edges: false }]),
          lines(curves),
          vectorField([{ ...view.heading, magnitude: 1 }], { colour: tk.fg, head: 8, width: 1.5 }),
          points(marks),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x$', limits: [0, WORLD.width], ticks: { interval: 1 } },
          y: { label: '$y$ (downwards)', limits: [0, WORLD.height], inverse: true, ticks: { interval: 1 } },
        },
      )
    },
    [map, state.fan, view, ray, shown, f.hit, tk],
  )

  const buildView = useCallback(
    (fig: Figure) => {
      const w = SCREEN_W / COLUMNS
      // Faces met across a horizontal grid line are drawn darker, as in Wolfenstein 3D.
      const shaded = darken(tk.tab0, 0.6)
      return cartesian(
        [
          polygons([
            ...view.vertical.x.map((x, i) => ({
              name: 'face across a vertical line',
              points: slice(x, view.vertical.h[i], w),
              colour: tk.tab0,
              opacity: 1,
              edges: false,
            })),
            ...view.horizontal.x.map((x, i) => ({
              name: 'face across a horizontal line',
              points: slice(x, view.horizontal.h[i], w),
              colour: shaded,
              opacity: 1,
              edges: false,
            })),
          ]),
          referenceLines({ x: [{ value: column, label: 'this ray' }] }, { colour: tk.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'screen column (pixels)', limits: [0, SCREEN_W] },
          y: { label: 'pixels from the horizon', limits: [-SCREEN_H / 2, SCREEN_H / 2] },
        },
      )
    },
    [view, column, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="One ray through the grid, step by step"
      caption={`${describe(tr, k)} Left: the map from above, with $y$ growing downwards as in the game's map and angles measured from the $+x$ axis towards $+y$. Walls are grey; the camera is the amber handle and the ink arrow is its heading. The ray (blue) is drawn up to the current crossing, and the dashed line is the rest of its way to the wall. Orange dots are the crossings so far on vertical grid lines and green squares those on horizontal ones; the two diamonds are the next crossing of each kind, and the analyser always takes the nearer one. The blue shaded square is the current cell, and an ink cross marks the hit. Drag the amber camera handle, or set the heading and the ray's angle within the 60° view. Right: the view this camera renders on a 320-pixel screen, one slice per 8-pixel column of height $f / p$, with $f \\approx 277$ pixels; faces met across a vertical grid line are blue and those across a horizontal line darker; the dashed line marks this ray's column.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label={<Tex>{'\\text{heading } \\theta \\; (^\\circ)'}</Tex>}
              value={state.heading}
              onChange={(v) => set({ heading: v })}
              min={-180}
              max={180}
              step={1}
            />
            <NumberField
              label={<Tex>{'\\text{ray angle from the heading } \\alpha \\; (^\\circ)'}</Tex>}
              value={state.offset}
              onChange={(v) => set({ offset: v })}
              min={-30}
              max={30}
              step={1}
            />
            <Toggle label="draw every column’s ray" value={state.fan} onChange={(v) => set({ fan: v })} />
          </div>
          <Player controller={playback} stamp={(s) => `step ${Math.min(s, count - 1)} of ${count - 1}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: `${k} of ${count - 1}` },
        { label: 'cell', value: cellName(f.cell) },
        { label: <Tex>{'t'}</Tex>, value: fmt(f.t) },
        { label: <Tex>{'t_x \\text{ (next vertical line)}'}</Tex>, value: f.hit ? '·' : fmt(f.nextX) },
        { label: <Tex>{'t_y \\text{ (next horizontal line)}'}</Tex>, value: f.hit ? '·' : fmt(f.nextY) },
        { label: <Tex>{'p = t \\cos\\alpha'}</Tex>, value: f.hit ? fmt(perp) : '·' },
        { label: <Tex>{'f / p \\text{ (pixels)}'}</Tex>, value: f.hit ? fmt(FOCAL / perp) : '·' },
      ]}
    >
      <div className="grid grid-cols-1 items-start gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildMap}
          overlay={
            <DraggablePoints
              points={[[state.x, state.y]]}
              labels={['camera']}
              colour={tk.tab3}
              constrain={chain(onGrid(0.05), inBox([1.05, 6.95], [1.05, 6.95]))}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ x: p[0], y: p[1] })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildView} />
      </div>
    </FigureFrame>
  )
}
