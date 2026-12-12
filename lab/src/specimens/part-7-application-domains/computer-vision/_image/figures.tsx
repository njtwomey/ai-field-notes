/**
 * "Classical vision: edges, corners and lines": a synthetic scene with known geometry (`scene.ts`) run through
 * omai-engine's image processing: Canny's stages (`cannyStages`) scored against the true edges; Harris and Shi–Tomasi
 * corners (`cornerHarris`, `cornerShiTomasi`, `peakLocalMax`) against the true corners; Hough lines and circles
 * (`houghLine`, `houghLinePeaks`, `houghCircle`) against the drawn ones; and morphology (`greyErosion` …
 * `whiteTophat`) and the Laplacian pyramid (`laplacianPyramid`) on the same scene.
 */
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines as lineLayer, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { image as im } from 'omai-engine/signal'
import { toFlat, type Tensor } from 'omai-engine/tensor'
import { houghLinePeaks, laplacianPyramid } from 'omai-engine/vision'
import { slot } from '@lab/kit/plot/data'
import { discFootprint, geometricScene } from './scene'

const fmt = (v: number) => formatNumber(v)
const SIZE = 96
const options = <T extends string>(o: Record<T, string>) =>
  (Object.entries(o) as [T, string][]).map(([value, label]) => ({ value, label }))

/** An image `[h, w]` as heatmap rows (row r at y = r; the y axis is inverted so row 0 is at the top). */
function cells(img: Tensor | Float64Array, h = SIZE, w = SIZE) {
  const v = img instanceof Float64Array ? img : toFlat(img)
  return {
    x: Array.from({ length: w }, (_, j) => j),
    y: Array.from({ length: h }, (_, i) => i),
    z: Array.from({ length: h }, (_, i) => Array.from(v.slice(i * w, (i + 1) * w))),
  }
}

/** Image axes: columns across, rows down, equal scale. */
const imageAxes = (h = SIZE, w = SIZE) => ({
  aspect: 'equal' as const,
  legend: false,
  x: { label: 'column', limits: [-0.5, w - 0.5] as [number, number] },
  y: { label: 'row', limits: [-0.5, h - 0.5] as [number, number], inverse: true },
})

/** The part of the line x cos θ + y sin θ = ρ inside the image, as (column, row) ends. */
function lineSegment(angle: number, distance: number, w: number, h: number) {
  const c = Math.cos(angle)
  const s = Math.sin(angle)
  const pts: [number, number][] = []
  if (Math.abs(s) > Math.abs(c)) for (const x of [0, w - 1]) pts.push([x, (distance - x * c) / s])
  else for (const y of [0, h - 1]) pts.push([(distance - y * s) / c, y])
  return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
}

const ring = (row: number, col: number, r: number) => {
  const a = Array.from({ length: 73 }, (_, k) => (2 * Math.PI * k) / 72)
  return { x: a.map((t) => col + r * Math.cos(t)), y: a.map((t) => row + r * Math.sin(t)) }
}

const SCENE = { noise: 0.05, rotation: 0.3 }
function useScene(noise: number, rotation: number) {
  return useMemo(() => geometricScene(0, { size: SIZE, noise, rotation }), [noise, rotation])
}

function SceneControls({
  noise,
  rotation,
  set,
}: {
  noise: number
  rotation: number
  set: (p: { noise?: number; rotation?: number }) => void
}) {
  return (
    <ControlPanel title="1 · scene" columns={2}>
      <NumberField label="noise σ" value={noise} onChange={(v) => set({ noise: v })} min={0} max={0.3} step={0.01} />
      <NumberField
        label="square rotation (rad)"
        value={rotation}
        onChange={(v) => set({ rotation: v })}
        min={-0.8}
        max={0.8}
        step={0.01}
      />
    </ControlPanel>
  )
}

// ── Edges ────────────────────────────────────────────────────────────────────────────────────────────────────────────

const STAGES = {
  smoothed: 'smoothed image',
  magnitude: 'gradient magnitude',
  suppressed: 'after non-maximum suppression',
  thresholded: 'strong (2) and weak (1) pixels',
  edges: 'edges after hysteresis',
} as const
type Stage = keyof typeof STAGES

export function CannySpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ ...SCENE, sigma: 1.4, low: 0.1, high: 0.25, stage: 'edges' as Stage })
  const { noise, rotation, sigma, low, high, stage } = values
  const scene = useScene(noise, rotation)
  const c = useMemo(() => {
    const max = Math.max(...toFlat(im.cannyStages(scene.image, { sigma, lowThreshold: 0, highThreshold: 0 }).magnitude))
    return im.cannyStages(scene.image, { sigma, lowThreshold: low * max, highThreshold: Math.max(low, high) * max })
  }, [scene, sigma, low, high])
  const shown = useMemo(() => cells(c[stage]), [c, stage])
  const input = useMemo(() => cells(scene.image), [scene])
  const score = useMemo(() => {
    const e = toFlat(c.edges)
    const truth = scene.edges
    const near = (a: ArrayLike<number>, b: ArrayLike<number>) => {
      let hit = 0
      let total = 0
      for (let r = 0; r < SIZE; r++)
        for (let k = 0; k < SIZE; k++) {
          if (!a[r * SIZE + k]) continue
          total++
          let ok = false
          for (let dr = -1; dr <= 1 && !ok; dr++)
            for (let dk = -1; dk <= 1; dk++) if (b[(r + dr) * SIZE + k + dk]) ok = true
          if (ok) hit++
        }
      return total ? hit / total : Number.NaN
    }
    return { precision: near(e, truth), recall: near(truth, e) }
  }, [c, scene])
  const truthPts = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    scene.edges.forEach((v, i) => {
      if (v) {
        x.push(i % SIZE)
        y.push(Math.floor(i / SIZE))
      }
    })
    return { x, y }
  }, [scene])
  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(input.z, {
            ...input,
            smooth: 'cells',
            ramp: 'greys',
            range: [0, 1],
            colourBar: false,
            label: 'intensity',
          }),
        ],
        {
          figure: fig,
          title: 'input',
          ...imageAxes(),
        },
      ),
    [input],
  )
  const buildStage = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(shown.z, { ...shown, smooth: 'cells', ramp: 'viridis', colourBar: false, label: STAGES[stage] }),
          ...(stage === 'edges' && truthPts.x.length > 0
            ? [points([{ name: 'true edges', x: truthPts.x, y: truthPts.y, colour: t.muted, size: 2, opacity: 0.6 }])]
            : []),
        ],
        { figure: fig, title: STAGES[stage], ...imageAxes() },
      ),
    [shown, stage, truthPts, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Canny edges, stage by stage"
      purpose="Canny's detector smooths, differentiates, thins the gradient to one-pixel ridges by non-maximum suppression, and links ridges by hysteresis: strong pixels are edges, weak ones only when connected to a strong one."
      controls={
        <div className="flex w-full flex-col gap-3">
          <SceneControls noise={noise} rotation={rotation} set={set} />
          <ControlPanel title="2 · Canny" columns={3}>
            <NumberField
              label="smoothing σ (px)"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.5}
              max={4}
              step={0.1}
            />
            <NumberField
              label="low threshold (× max |∇|)"
              value={low}
              onChange={(v) => set({ low: v })}
              min={0.01}
              max={0.6}
              step={0.01}
            />
            <NumberField
              label="high threshold (× max |∇|)"
              value={high}
              onChange={(v) => set({ high: v })}
              min={0.02}
              max={0.9}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="3 · show">
            <Select label="stage" value={stage} options={options(STAGES)} onChange={(v) => set({ stage: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'precision (within 1 px)', value: `${Math.round(100 * score.precision)}%` },
        { label: 'recall (within 1 px)', value: `${Math.round(100 * score.recall)}%` },
        { label: 'thresholds |∇|', value: `${fmt(c.low)}, ${fmt(c.high)}` },
      ]}
      caption="Left: the input, a rotated square, a disc and two one-pixel lines with Gaussian noise. Right: the chosen stage of omai-engine cannyStages; in the last stage the true edges of the clean scene are drawn faintly under the detected ones. Raise the noise and the weak threshold to see spurious edges; raise σ to suppress them at the cost of rounded corners and merged lines. Precision is the share of detected edge pixels within one pixel of a true edge; recall the share of true edge pixels within one pixel of a detected one."
    >
      <div className="grid w-full gap-3 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildInput} />
        <ResponsiveChart aspect={1} build={buildStage} />
      </div>
    </FigureFrame>
  )
}

// ── Corners, lines and circles ───────────────────────────────────────────────────────────────────────────────────────

type CornerMethod = 'harris' | 'shi-tomasi'
const RADII = Array.from({ length: 11 }, (_, k) => 11 + k)

/**
 * The strongest circles of a Hough circle accumulator `[radii, h, w]`: local maxima of each radius's plane above
 * the threshold, strongest first, keeping centres at least `separation` pixels from one already kept.
 */
function circlePeaks(acc: Tensor, radii: readonly number[], threshold: number, count: number, separation = 5) {
  const [, h, w] = acc.shape
  const flat = toFlat(acc)
  const found: { row: number; col: number; radius: number; score: number }[] = []
  radii.forEach((radius, k) => {
    const plane = flat.slice(k * h * w, (k + 1) * h * w)
    for (const [row, col] of im.peakLocalMax(cellsOf(plane, h, w), {
      minDistance: 3,
      thresholdAbs: threshold,
      excludeBorder: false,
    }))
      found.push({ row, col, radius, score: plane[row * w + col] })
  })
  found.sort((a, b) => b.score - a.score)
  const kept: typeof found = []
  for (const f of found) {
    if (kept.length >= count) break
    if (kept.every((q) => Math.hypot(q.row - f.row, q.col - f.col) >= separation)) kept.push(f)
  }
  return kept
}
const cellsOf = (v: ArrayLike<number>, h: number, w: number) =>
  Array.from({ length: h }, (_, i) => Array.from({ length: w }, (__, j) => v[i * w + j]))

export function FeaturesSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    ...SCENE,
    method: 'harris' as CornerMethod,
    sigma: 1.5,
    relative: 0.1,
    lineThreshold: 0.5,
    circleThreshold: 0.55,
  })
  const { noise, rotation, method, sigma, relative, lineThreshold, circleThreshold } = values
  const scene = useScene(noise, rotation)
  const response = useMemo(
    () => (method === 'harris' ? im.cornerHarris(scene.image, { sigma }) : im.cornerShiTomasi(scene.image, sigma)),
    [scene, method, sigma],
  )
  const found = useMemo(
    () => im.peakLocalMax(response, { minDistance: 4, thresholdRel: relative }).map(([row, col]) => ({ row, col })),
    [response, relative],
  )
  const edges = useMemo(
    () => im.cannyStages(scene.image, { sigma: 1.4, useQuantiles: true, lowThreshold: 0.75, highThreshold: 0.9 }).edges,
    [scene],
  )
  const acc = useMemo(() => im.houghLine(edges), [edges])
  const lines = useMemo(() => {
    const max = Math.max(...toFlat(acc.accumulator))
    const [nd, nt] = acc.accumulator.shape
    return houghLinePeaks(
      acc.accumulator,
      { thetas: acc.thetas, distances: acc.distances, shape: [nd, nt] },
      { threshold: lineThreshold * max, numPeaks: 6 },
    )
  }, [acc, lineThreshold])
  const circles = useMemo(
    () => circlePeaks(im.houghCircle(edges, RADII), RADII, circleThreshold, 3),
    [edges, circleThreshold],
  )
  const img = useMemo(() => cells(scene.image), [scene])
  const resp = useMemo(() => cells(response), [response])
  const accR = useMemo(() => {
    const [nd, nt] = acc.accumulator.shape
    return { x: Array.from(acc.thetas), y: Array.from(acc.distances), z: cellsOf(toFlat(acc.accumulator), nd, nt) }
  }, [acc])
  // Corners matched to the truth within 3 px.
  const hits = scene.corners.filter((q) => found.some((p) => Math.hypot(p.row - q.row, p.col - q.col) <= 3)).length
  const respMax = useMemo(() => Math.max(1e-12, ...toFlat(response).map(Math.abs)), [response])

  const buildCorners = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(resp.z, {
            ...resp,
            smooth: 'cells',
            ramp: 'rdbu',
            centre: 0,
            range: [-respMax, respMax],
            colourBar: false,
            label: 'response',
          }),
          ...(found.length > 0
            ? [
                points([
                  {
                    name: 'detected corners',
                    x: found.map((p) => p.col),
                    y: found.map((p) => p.row),
                    colour: slot(t, 0),
                    size: 14,
                  },
                ]),
              ]
            : []),
          points([
            {
              name: 'true corners',
              x: scene.corners.map((p) => p.col),
              y: scene.corners.map((p) => p.row),
              colour: t.fg,
              size: 7,
              symbol: 'rect',
            },
          ]),
        ],
        { figure: fig, title: 'corner response', ...imageAxes() },
      ),
    [resp, respMax, found, scene, t],
  )
  const buildAccumulator = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(accR.z, { ...accR, ramp: 'viridis', colourBar: false, label: 'votes' }),
          ...(lines.length > 0
            ? [
                points([
                  {
                    name: 'peaks',
                    x: lines.map((l) => l.theta),
                    y: lines.map((l) => l.rho),
                    colour: slot(t, 0),
                    size: 14,
                  },
                ]),
              ]
            : []),
          points([
            {
              name: 'true lines',
              x: scene.lines.map((l) => l.angle),
              y: scene.lines.map((l) => l.distance),
              colour: t.fg,
              size: 7,
              symbol: 'rect',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'line accumulator',
          legend: false,
          x: { label: 'θ (rad)', limits: [-Math.PI / 2, Math.PI / 2] },
          y: { label: 'ρ (px)', limits: [accR.y[0], accR.y[accR.y.length - 1]] },
        },
      ),
    [accR, lines, scene, t],
  )
  const buildDetected = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        heatmap(img.z, {
          ...img,
          smooth: 'cells',
          ramp: 'greys',
          range: [0, 1.2],
          colourBar: false,
          label: 'intensity',
          opacity: 0.6,
        }),
      ]
      if (lines.length > 0) {
        const segs = lines.map((l) => lineSegment(l.theta, l.rho, SIZE, SIZE))
        layers.push(
          lineLayer([
            {
              name: 'lines',
              x: segs.flatMap((s) => [...s.x, Number.NaN]),
              y: segs.flatMap((s) => [...s.y, Number.NaN]),
              colour: slot(t, 0),
            },
          ]),
        )
      }
      if (circles.length > 0) {
        const rings = circles.map((q) => ring(q.row, q.col, q.radius))
        layers.push(
          lineLayer([
            {
              name: 'circles',
              x: rings.flatMap((r) => [...r.x, Number.NaN]),
              y: rings.flatMap((r) => [...r.y, Number.NaN]),
              colour: slot(t, 1),
            },
          ]),
        )
      }
      return cartesian(layers, { figure: fig, title: 'detected lines and circles', ...imageAxes() })
    },
    [img, lines, circles, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Corners, lines and circles"
      purpose="Corners are where the structure tensor has two large eigenvalues; lines and circles are the peaks of a Hough accumulator in which every edge pixel votes for every shape through it."
      controls={
        <div className="flex w-full flex-col gap-3">
          <SceneControls noise={noise} rotation={rotation} set={set} />
          <ControlPanel title="2 · corners" columns={3}>
            <Select
              label="response"
              value={method}
              options={[
                { value: 'harris' as CornerMethod, label: 'Harris det − k tr²' },
                { value: 'shi-tomasi' as CornerMethod, label: 'Shi–Tomasi λ_min' },
              ]}
              onChange={(v) => set({ method: v })}
            />
            <NumberField
              label="window σ"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.5}
              max={4}
              step={0.1}
            />
            <NumberField
              label="threshold (× max)"
              value={relative}
              onChange={(v) => set({ relative: v })}
              min={0.01}
              max={0.6}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="3 · Hough" columns={2}>
            <NumberField
              label="line votes (× max)"
              value={lineThreshold}
              onChange={(v) => set({ lineThreshold: v })}
              min={0.2}
              max={0.95}
              step={0.01}
            />
            <NumberField
              label="circle score"
              value={circleThreshold}
              onChange={(v) => set({ circleThreshold: v })}
              min={0.2}
              max={1}
              step={0.01}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'corners found / true corners hit', value: `${found.length} / ${hits} of 4` },
        { label: 'lines (θ, ρ)', value: lines.map((l) => `(${fmt(l.theta)}, ${fmt(l.rho)})`).join(' ') || 'none' },
        {
          label: 'true lines (θ, ρ)',
          value: scene.lines.map((l) => `(${fmt(l.angle)}, ${fmt(l.distance)})`).join(' '),
        },
        {
          label: 'circles (row, col, r)',
          value: circles.map((q) => `(${q.row}, ${q.col}, ${q.radius})`).join(' ') || 'none',
        },
        {
          label: 'true circle',
          value: scene.circles.map((q) => `(${fmt(q.row)}, ${fmt(q.col)}, ${fmt(q.radius)})`).join(' '),
        },
      ]}
      caption="Left: the corner response of the scene (Harris or Shi–Tomasi, Gaussian window σ) with its local maxima above the threshold (large dots, first colour) and the square's true corners (small ink squares; a found corner is an ink square inside a dot). Harris responds negatively along edges; the lines' crossings with the square also make corners. Middle: the line accumulator over (θ, ρ) built from Canny edges, with the detected peaks (large dots) and the true parameters (small ink squares). Right: the scene with the detected lines and circles drawn over it (circles searched for radii 11–21 px; the circle score is the share of a radius's perimeter that voted). The square's straight sides are lines too. Canny marks both sides of a one-pixel line, so the peaks for the drawn lines sit a pixel or two in ρ from the truth. Raise the noise to see the accumulator blur and false peaks pass the thresholds."
    >
      <div className="grid w-full gap-3 md:grid-cols-3">
        <ResponsiveChart aspect={1} build={buildCorners} />
        <ResponsiveChart aspect={1} build={buildAccumulator} />
        <ResponsiveChart aspect={1} build={buildDetected} />
      </div>
    </FigureFrame>
  )
}

// ── Morphology and pyramids ──────────────────────────────────────────────────────────────────────────────────────────

const OPS = {
  erode: 'erosion',
  dilate: 'dilation',
  opening: 'opening',
  closing: 'closing',
  gradient: 'morphological gradient',
  tophat: 'white top-hat',
} as const
type Op = keyof typeof OPS
const OPERATIONS: Record<Op, (x: Tensor, o: { footprint: number[][] }) => Tensor> = {
  erode: im.greyErosion,
  dilate: im.greyDilation,
  opening: im.greyOpening,
  closing: im.greyClosing,
  gradient: im.morphologicalGradient,
  tophat: im.whiteTophat,
}
const LEVELS = 4

export function MorphologySpecimen() {
  const { values, set } = useParams({ ...SCENE, op: 'opening' as Op, radius: 2, level: 1 })
  const { noise, rotation, op, radius } = values
  const scene = useScene(noise, rotation)
  const out = useMemo(
    () => cells(OPERATIONS[op](scene.image, { footprint: discFootprint(radius) })),
    [scene, op, radius],
  )
  const pyr = useMemo(() => laplacianPyramid(scene.image, LEVELS), [scene])
  const level = Math.min(values.level, pyr.length - 1)
  const lap = pyr[level]
  const [lh, lw] = lap.shape
  const residual = level === pyr.length - 1
  const lapCells = useMemo(() => cells(lap, lh, lw), [lap, lh, lw])
  const lapMax = useMemo(() => Math.max(1e-12, ...toFlat(lap).map(Math.abs)), [lap])
  const buildMorph = useCallback(
    (fig: Figure) =>
      cartesian([heatmap(out.z, { ...out, smooth: 'cells', ramp: 'viridis', colourBar: false, label: 'value' })], {
        figure: fig,
        title: OPS[op],
        ...imageAxes(),
      }),
    [out, op],
  )
  const buildLevel = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(lapCells.z, {
            ...lapCells,
            smooth: 'cells',
            ...(residual
              ? { ramp: 'viridis' as const }
              : { ramp: 'rdbu' as const, centre: 0, range: [-lapMax, lapMax] as const }),
            colourBar: false,
            label: 'value',
          }),
        ],
        {
          figure: fig,
          title: residual ? 'low-pass residual' : `band-pass level ${level}`,
          ...imageAxes(lh, lw),
          x: { label: 'column (level pixels)', limits: [-0.5, lw - 0.5] },
        },
      ),
    [lapCells, residual, lapMax, level, lh, lw],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Morphology and the Laplacian pyramid"
      purpose="Morphology filters by shape: erosion and dilation take the minimum and maximum over a structuring element, and opening and closing combine them to remove bright or dark details smaller than it. A Laplacian pyramid splits the image into band-pass levels, each a Gaussian level minus the expansion of the next."
      controls={
        <div className="flex w-full flex-col gap-3">
          <SceneControls noise={noise} rotation={rotation} set={set} />
          <ControlPanel title="2 · morphology" columns={2}>
            <Select label="operation" value={op} options={options(OPS)} onChange={(v) => set({ op: v })} />
            <NumberField
              label="disc radius (px)"
              value={radius}
              onChange={(v) => set({ radius: v })}
              min={1}
              max={6}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · Laplacian pyramid">
            <NumberField
              label="level"
              value={values.level}
              onChange={(v) => set({ level: v })}
              min={0}
              max={LEVELS}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'level size', value: `${lh} × ${lw}` },
        { label: 'levels', value: pyr.length },
      ]}
      caption="Left: the scene after the chosen operation with a flat disc of the chosen radius: opening removes the one-pixel lines (they are thinner than the disc) and keeps the square and disc; closing fills dark gaps; the gradient outlines the shapes; the top-hat keeps only the thin bright lines. Right: one level of the Laplacian pyramid (diverging scale): level 0 holds the finest detail (edges and noise), deeper levels coarser structure, and the last is the low-pass residual."
    >
      <div className="grid w-full gap-3 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildMorph} />
        <ResponsiveChart aspect={1} build={buildLevel} />
      </div>
    </FigureFrame>
  )
}
