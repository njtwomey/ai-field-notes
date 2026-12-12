import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points as pointLayer, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  Choice,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useOverlay,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import {
  AXIS,
  accumulate,
  clipLine,
  edgePoints,
  findPeaks,
  grid,
  pointCloud,
  rasterise,
  rhoBin,
  sceneImage,
  votingColumns,
  type EdgePoint,
  type Scene,
} from './hough'

/** Pointer moves, leaves and presses over a chart, reported in data coordinates. */
function PointerTool({
  onMove,
  onLeave,
  onPress,
}: {
  onMove: (p: [number, number]) => void
  onLeave: () => void
  onPress?: (p: [number, number]) => void
}) {
  const { dataOf } = useOverlay()
  const at = (e: { clientX: number; clientY: number }): [number, number] => {
    const p = dataOf(e)
    return [p[0], p[1]]
  }
  return (
    <Backdrop
      cursor="crosshair"
      onPointerMove={(e) => onMove(at(e))}
      onPointerLeave={() => onLeave()}
      {...(onPress ? { onPointerDown: (e: { clientX: number; clientY: number }) => onPress(at(e)) } : {})}
    />
  )
}

type Show = 'edges' | 'image'
const SHOWS: { value: Show; label: string }[] = [
  { value: 'edges', label: 'edge points' },
  { value: 'image', label: 'image' },
]

const SCENES: { value: Scene; label: string }[] = [
  { value: 'grid', label: 'chessboard' },
  { value: 'corridor', label: 'corridor' },
  { value: 'house', label: 'house' },
  { value: 'circles', label: 'circles + line' },
  { value: 'points', label: 'point cloud' },
]

/** Lines worth keeping in each scene: its true line count, so extra peaks are a choice the reader makes. */
const DEFAULT_LINES: Record<Scene, number> = { grid: 14, corridor: 6, house: 8, circles: 1, points: 3 }

/** A point votes only within this many degrees of its gradient direction when direction voting is on. */
const DIRECTION_WINDOW = 5
/** Hovering within this many pixels of an edge point snaps to it. */
const SNAP = 2.5

type Hover = { kind: 'point'; x: number; y: number; snapped: boolean } | { kind: 'cell'; j: number; k: number } | null

/** Line segments as one overlay path, broken between segments by NaN points. */
function segmentsPath(lines: { theta: number; rho: number }[]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (const l of lines) {
    const ends = clipLine(l.theta, l.rho)
    if (!ends) continue
    x.push(ends[0][0], ends[1][0], NaN)
    y.push(ends[0][1], ends[1][1], NaN)
  }
  return { x, y }
}

/** Linked views of the Hough transform: an image with its edge points, and the (θ, ρ) accumulator they vote into. */
export function HoughExplorer() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    scene: 'corridor' as Scene,
    show: 'edges' as Show,
    pixelNoise: 0.04,
    threshold: 0.2,
    positionNoise: 1,
    clutter: 80,
    dTheta: 1,
    dRho: 1.5,
    lines: DEFAULT_LINES.corridor,
    directional: false as boolean,
    logScale: true as boolean,
    seed: 1,
  })
  const { scene, show, pixelNoise, threshold, positionNoise, clutter } = state
  const [added, setAdded] = useState<EdgePoint[]>([])
  const [hover, setHover] = useState<Hover>(null)

  // A new scene starts from its own line count, without the points added to the last one.
  const lastScene = useRef(scene)
  useEffect(() => {
    if (lastScene.current === scene) return
    lastScene.current = scene
    set({ lines: DEFAULT_LINES[scene] })
    setAdded([])
    setHover(null)
  }, [scene, set])

  const image = useMemo(
    () => (scene === 'points' ? null : sceneImage(scene, pixelNoise, state.seed)),
    [scene, pixelNoise, state.seed],
  )
  const detected = useMemo(
    () => (image ? edgePoints(image, threshold) : pointCloud(positionNoise, clutter, state.seed)),
    [image, threshold, positionNoise, clutter, state.seed],
  )
  const points = useMemo(() => [...detected, ...added], [detected, added])
  const shown = useMemo(() => (image && show === 'image' ? image : rasterise(detected)), [image, show, detected])

  const g = useMemo(() => grid(state.dTheta, state.dRho), [state.dTheta, state.dRho])
  const voteWindow = state.directional ? DIRECTION_WINDOW : null
  const { acc, votes } = useMemo(() => accumulate(g, points, voteWindow), [g, points, voteWindow])
  const z = useMemo(
    () => (state.logScale ? acc.map((row) => row.map((v) => Math.log1p(v))) : acc),
    [acc, state.logScale],
  )
  const peaks = useMemo(() => findPeaks(g, acc, state.lines), [g, acc, state.lines])

  // Everything the hover changes is an overlay or the marker, which the charts patch without redrawing their grids.
  const hoveredCell = hover?.kind === 'cell' ? hover : null
  const hoveredPoint = hover?.kind === 'point' ? hover : null
  const voters = useMemo(() => {
    if (!hoveredCell) return []
    const { j, k } = hoveredCell
    return points.filter(
      (p) =>
        rhoBin(g, p.x * g.cos[j] + p.y * g.sin[j]) === k &&
        (voteWindow === null || votingColumns(g, p, voteWindow).includes(j)),
    )
  }, [hoveredCell, points, g, voteWindow])

  // The heat maps are memoised apart from the overlays, so a hover redraws only the marks.
  const imageLayer = useMemo(
    () =>
      heatmap(shown, {
        x: AXIS,
        y: AXIS,
        smooth: 'cells',
        ramp: palette.sequential,
        range: SHOWN_RANGE,
        opacity: 0.85,
        colourBar: false,
        label: image && show === 'image' ? 'intensity' : 'edge',
      }),
    [shown, image, show],
  )
  const accumulatorLayer = useMemo(
    () =>
      heatmap(z, {
        x: g.thetas,
        y: g.rhos,
        smooth: 'cells',
        ramp: palette.sequential,
        label: state.logScale ? 'log(1 + votes)' : 'votes',
      }),
    [z, g, state.logScale],
  )

  const imageChart = useCallback(
    (fig: Figure) => {
      const found = segmentsPath(peaks)
      const probe = hoveredCell ? segmentsPath([{ theta: g.thetas[hoveredCell.j], rho: g.rhos[hoveredCell.k] }]) : null
      const lit = hoveredCell ? voters : hoveredPoint ? [hoveredPoint] : []
      const marks: Layer[] = [
        lines([
          { name: 'detected lines', ...found, colour: tk.fg, width: 2 },
          ...(probe ? [{ name: 'line of hovered cell', ...probe, colour: tk.tab1 }] : []),
        ]),
      ]
      if (lit.length)
        marks.push(
          pointLayer([
            { name: 'hovered point or voters', x: lit.map((p) => p.x), y: lit.map((p) => p.y), colour: tk.tab1 },
          ]),
        )
      if (added.length)
        marks.push(
          pointLayer([{ name: 'added points', x: added.map((p) => p.x), y: added.map((p) => p.y), colour: tk.tab2 }]),
        )
      return cartesian([imageLayer, ...marks], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: 'x (pixels)', limits: [AXIS[0], AXIS[AXIS.length - 1]] },
        y: { label: 'y (pixels)', limits: [AXIS[0], AXIS[AXIS.length - 1]] },
      })
    },
    [imageLayer, peaks, hoveredCell, hoveredPoint, voters, added, g, tk],
  )

  const marker: [number, number] | undefined = hoveredCell
    ? [g.thetas[hoveredCell.j], g.rhos[hoveredCell.k]]
    : undefined
  const houghChart = useCallback(
    (fig: Figure) => {
      const marks: Layer[] = []
      if (peaks.length)
        marks.push(
          pointLayer([
            {
              name: 'peaks',
              x: peaks.map((p) => p.theta),
              y: peaks.map((p) => p.rho),
              colour: tk.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        )
      if (hoveredPoint)
        marks.push(
          lines([
            {
              name: 'sinusoid of hovered point',
              x: g.thetas,
              y: g.thetas.map((_, j) => hoveredPoint.x * g.cos[j] + hoveredPoint.y * g.sin[j]),
              colour: tk.tab1,
            },
          ]),
        )
      if (marker)
        marks.push(pointLayer([{ name: 'hovered cell', x: [marker[0]], y: [marker[1]], colour: tk.fg, size: 9 }]))
      return cartesian([accumulatorLayer, ...marks], {
        figure: fig,
        legend: false,
        x: { label: 'θ (degrees)', limits: [g.thetas[0], g.thetas[g.thetas.length - 1]] },
        y: { label: 'ρ (pixels)', limits: [g.rhos[0], g.rhos[g.rhos.length - 1]] },
      })
    },
    [accumulatorLayer, peaks, hoveredPoint, marker, g, tk],
  )

  const onImageMove = ([x, y]: [number, number]) => {
    let best: EdgePoint | null = null
    let d = SNAP
    for (const p of points) {
      const dd = Math.hypot(p.x - x, p.y - y)
      if (dd < d) {
        d = dd
        best = p
      }
    }
    setHover(best ? { kind: 'point', x: best.x, y: best.y, snapped: true } : { kind: 'point', x, y, snapped: false })
  }
  const onHoughMove = ([theta, rho]: [number, number]) => {
    const nT = g.thetas.length
    const j = ((Math.round(theta / g.dTheta) % nT) + nT) % nT
    const k = rhoBin(g, rho)
    setHover((h) => (h?.kind === 'cell' && h.j === j && h.k === k ? h : { kind: 'cell', j, k }))
  }

  const hoverText = hoveredCell
    ? `θ = ${formatNumber(g.thetas[hoveredCell.j])}°, ρ = ${formatNumber(g.rhos[hoveredCell.k])}: ${acc[hoveredCell.k][hoveredCell.j]} votes`
    : hoveredPoint
      ? `(${formatNumber(hoveredPoint.x)}, ${formatNumber(hoveredPoint.y)})${hoveredPoint.snapped ? ', an edge point' : ''}`
      : 'none'

  const isPoints = scene === 'points'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hough voting on edge points"
      caption={
        <>
          Left: an image or its edge points, with the origin at the centre and y up, and the detected lines drawn over
          it. Right: the accumulator. Each edge point adds one vote along its sinusoid ρ = x cos θ + y sin θ, and
          diamonds mark the peaks. Hover over the image to see a point&apos;s sinusoid. Hover over the accumulator to
          see that cell&apos;s line and the points that voted for it. Click the image to add a point. Every edge of the
          corridor passes through one vanishing point, so its peaks lie on that point&apos;s sinusoid. The chessboard
          gives two columns of peaks, at 15° and 105°. With circles, only the straight edge makes a sharp peak.
        </>
      }
      controls={
        <>
          <Select label="image" value={scene} options={SCENES} onChange={(v) => set({ scene: v })} />
          {!isPoints ? (
            <>
              <Choice label="left panel" value={show} options={SHOWS} onChange={(v) => set({ show: v })} />
              <NumberField
                label="pixel noise σ"
                value={pixelNoise}
                onChange={(v) => set({ pixelNoise: v })}
                min={0}
                max={0.3}
                step={0.01}
                format={(v) => v.toFixed(2)}
              />
              <NumberField
                label="edge threshold (share of the largest gradient)"
                value={threshold}
                onChange={(v) => set({ threshold: v })}
                min={0.05}
                max={0.8}
                step={0.05}
                format={(v) => v.toFixed(2)}
              />
            </>
          ) : (
            <>
              <NumberField
                label="position noise σ (pixels)"
                value={positionNoise}
                onChange={(v) => set({ positionNoise: v })}
                min={0}
                max={4}
                step={0.25}
              />
              <NumberField
                label="clutter points"
                value={clutter}
                onChange={(v) => set({ clutter: v })}
                min={0}
                max={300}
                step={1}
                integer
                ladder={[0, 40, 80, 150, 300]}
              />
            </>
          )}
          <NumberField
            label="θ bin width (degrees)"
            value={state.dTheta}
            onChange={(v) => set({ dTheta: v })}
            min={1}
            max={6}
            step={1}
            integer
          />
          <NumberField
            label="ρ bin width (pixels)"
            value={state.dRho}
            onChange={(v) => set({ dRho: v })}
            min={1}
            max={6}
            step={0.5}
          />
          <NumberField
            label="lines to keep"
            value={state.lines}
            onChange={(v) => set({ lines: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Toggle
            label="vote along the gradient direction only"
            value={state.directional}
            onChange={(v) => set({ directional: v })}
          />
          <Toggle label="log colour scale" value={state.logScale} onChange={(v) => set({ logScale: v })} />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
          <div className="flex gap-2 self-end">
            <Button variant="outline" size="sm" onClick={() => setAdded([])} disabled={added.length === 0}>
              clear added points
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'edge points', value: String(points.length) },
        { label: 'accumulator', value: `${g.thetas.length} × ${g.rhos.length}` },
        { label: 'votes cast', value: String(votes) },
        { label: 'top peak', value: peaks.length ? `${peaks[0].votes} votes` : 'none' },
        { label: 'hovered', value: hoverText },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          label="Image plane with edge points and detected lines"
          build={imageChart}
          overlay={
            <PointerTool
              onMove={onImageMove}
              onLeave={() => setHover(null)}
              onPress={([x, y]) => setAdded((a) => [...a, { x, y }])}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          label="Hough accumulator over theta and rho"
          build={houghChart}
          overlay={<PointerTool onMove={onHoughMove} onLeave={() => setHover(null)} />}
        />
      </div>
    </FigureFrame>
  )
}

const SHOWN_RANGE: [number, number] = [0, 1]
