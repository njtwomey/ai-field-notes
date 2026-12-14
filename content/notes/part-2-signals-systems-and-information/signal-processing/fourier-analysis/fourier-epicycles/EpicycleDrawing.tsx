import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { cartesian, type Layer, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import {
  chainOrder,
  curveSpectrum,
  epicycleJoints,
  keptTerms,
  partialSum,
  type CurveSpectrum,
} from 'omai-engine/signal'
import { freehandPath, glyphPath, loadFont, type Pt } from './paths'
import { SHAPES, shapePath, type ShapeGroup } from './shapes'

type Path = { x: number[]; y: number[] }

/** Samples per closed curve: the DFT length, so there are N − 1 rotating terms. */
const N = 4096
/**
 * Default time steps per cycle, independent of N. At 60 frames per second a cycle takes about 9 minutes, slow enough
 * for the default 100× zoom on the pen to follow the small fast arrows.
 */
const STEPS = 32768
/** The traced curve is evaluated on a grid four times finer than the frames, for a smooth line. */
const FINE = 4 * N
const MAX_CIRCLES = 80
const MAX_ARROWS = 40
const RANGE: [number, number] = [-1.25, 1.25]
/** Circles and arcs in the zoomed view: points per circle, and the smallest radius drawn, as a share of the window. */
const ARC_POINTS = 48
const MIN_ZOOM_RADIUS = 1 / 200
/** Points on the stretch of traced curve drawn in the zoomed view, evaluated exactly rather than read off the grid. */
const ZOOM_TRACE_POINTS = 200

type Source = 'draw' | 'type' | ShapeGroup
const SOURCES: { value: Source; label: string }[] = [
  { value: 'type', label: 'a typed character' },
  { value: 'icons', label: 'an icon' },
  { value: 'drawings', label: 'a drawing' },
  { value: 'curves', label: 'a curve' },
  { value: 'draw', label: 'draw your own' },
]

const CHARS = [
  ...'&@?§¶ßæœøþðπΣΩλξζβγδεφψω∂∞∫√∮ℵ♪♣♠♥',
  ...'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
  ...'abcdefghijklmnopqrstuvwxyz',
  ...'0123456789',
]

/** Fonts the site loads anyway (KaTeX for the maths, Geist for the interface), and the browser's monospace. */
const FONTS = [
  { value: 'cm-italic', label: 'Computer Modern italic', family: 'KaTeX_Main', style: 'italic' },
  { value: 'cm', label: 'Computer Modern', family: 'KaTeX_Main', style: '' },
  { value: 'cm-bold', label: 'Computer Modern bold', family: 'KaTeX_Main', style: 'bold' },
  { value: 'fraktur', label: 'Fraktur', family: 'KaTeX_Fraktur', style: '' },
  { value: 'script', label: 'Script (capitals)', family: 'KaTeX_Script', style: '' },
  { value: 'geist', label: 'Geist', family: '"Geist Variable"', style: '' },
  { value: 'geist-black', label: 'Geist black', family: '"Geist Variable"', style: '900' },
  { value: 'mono', label: 'monospace', family: 'monospace', style: '' },
] as const
type FontKey = (typeof FONTS)[number]['value']

const KEEPS: { value: 'count' | 'energy'; label: string }[] = [
  { value: 'count', label: 'a number of terms' },
  { value: 'energy', label: 'a share of the energy' },
]

const ORDERS = [
  { value: 'magnitude', label: 'largest first' },
  { value: 'speed', label: 'slowest first: 0, 1, −1, 2, −2, …' },
  { value: 'frequency', label: 'by frequency, most negative first' },
  { value: 'random', label: 'random' },
] as const
type Order = (typeof ORDERS)[number]['value']

const optionsOf = (group: ShapeGroup) =>
  SHAPES.filter((s) => s.group === group).map((s) => ({ value: s.id, label: s.label }))
const toPath = (p: readonly Pt[]): Path => ({ x: p.map((q) => q[0]), y: p.map((q) => q[1]) })

/**
 * Complex Fourier coefficients c_k = (1/N) Σ_n z_n e^{−2πikn/N} of the closed curve z = x + iy (omai's
 * `curveSpectrum`: DFT order, frequencies, magnitudes, bins by magnitude and the energy about the centroid).
 */
const spectrum = (path: Path): CurveSpectrum => curveSpectrum(path.x.map((x, i) => [x, path.y[i]] as const))

/** An arrow of the chain: tail, tip and head size in pixels. */
type Arrow = { from: [number, number]; to: [number, number]; head: number }

/** The arrows as two layers, large heads and small, in ink (vectorField takes one head size per layer). */
function arrowLayers(arrows: readonly Arrow[], tk: Tokens): Layer[] {
  const big = arrows.filter((a) => a.head >= 6)
  const small = arrows.filter((a) => a.head < 6)
  return [big, small]
    .map((group, i) =>
      group.length === 0
        ? null
        : vectorField(
            group.map((a) => ({ from: a.from, to: a.to, magnitude: 1 })),
            { colour: tk.fg, width: 1, head: i === 0 ? 8 : 5 },
          ),
    )
    .filter((l): l is Layer => l !== null)
}

/** Draws one stroke in data coordinates: press, drag and release anywhere on the chart. */
function StrokeTool({ onPoint, onDone }: { onPoint: (p: readonly [number, number]) => void; onDone: () => void }) {
  const { dataOf } = useOverlay()
  const [down, setDown] = useState(false)
  return (
    <Backdrop
      cursor="crosshair"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        setDown(true)
        onPoint(dataOf(e))
      }}
      onPointerMove={(e) => {
        if (down) onPoint(dataOf(e))
      }}
      onPointerUp={() => {
        if (!down) return
        setDown(false)
        onDone()
      }}
    />
  )
}

/**
 * A closed curve redrawn by its complex Fourier series: one rotating arrow per kept coefficient, chained tip to tail,
 * with the traced partial sum. Shapes are typed characters (traced from the rendered font), icons, drawings, curves,
 * or the reader's own stroke; all are resampled by arc length in the browser (paths.ts, shapes.ts).
 */
export function EpicycleDrawing() {
  const tk = useTokens()
  const { values, set } = useParams({
    source: 'curves' as Source,
    char: '&',
    font: 'cm-italic' as FontKey,
    icons: 'clef-treble',
    drawings: 'brontosaurus',
    curves: 'moore',
    keep: 'count' as 'count' | 'energy',
    terms: 244,
    energy: 99.5,
    order: 'frequency' as Order,
    seed: 1,
    target: true as boolean,
    circles: true as boolean,
    zoomed: true as boolean,
    zoom: 100,
    steps: STEPS,
  })
  const source = values.source
  const font = FONTS.find((f) => f.value === values.font) ?? FONTS[0]

  // Glyphs are traced from the rendered font, so wait for the browser to load it, then trace again.
  const [loaded, setLoaded] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    const key = `${font.style} ${font.family}`
    loadFont(font.family, font.style).finally(() => live && setLoaded(key))
    return () => {
      live = false
    }
  }, [font])

  // The reader's stroke while the pointer is down, and the closed, resampled curve made from the last stroke.
  const [stroke, setStroke] = useState<Pt[] | null>(null)
  const [drawn, setDrawn] = useState<Path | null>(null)

  const shapeId = source === 'icons' || source === 'drawings' || source === 'curves' ? values[source] : null
  const path: Path | null = useMemo(() => {
    if (source === 'draw') return drawn
    if (source === 'type') {
      if (loaded === null) return null
      const p = glyphPath(values.char, font.family, N, font.style)
      return p.length === N ? toPath(p) : null
    }
    return shapeId ? toPath(shapePath(shapeId, N)) : null
  }, [source, drawn, loaded, values.char, font, shapeId])

  const spec = useMemo(() => (path ? spectrum(path) : null), [path])

  // Kept bins: the K largest coefficients, K set directly or as the fewest that reach the energy share.
  const kept = useMemo(() => {
    if (!spec) return []
    return keptTerms(spec, values.keep === 'count' ? { count: values.terms } : { energy: values.energy / 100 })
  }, [spec, values.keep, values.terms, values.energy])

  const order = values.order
  const chain = useMemo(
    () => (spec ? chainOrder(spec, kept, order, keyFromPath(0, values.seed)) : []),
    [spec, kept, order, values.seed],
  )
  const terms = useMemo(() => {
    if (!spec) return null
    return {
      radius: chain.map((b) => spec.magnitude[b]),
      // Plain copies for the per-point sums of the zoomed view.
      re: chain.map((b) => spec.re[b]),
      im: chain.map((b) => spec.im[b]),
      freq: chain.map((b) => 2 * Math.PI * spec.k[b]),
    }
  }, [spec, chain])
  const trace = useMemo(() => (spec ? partialSum(spec, kept, FINE) : null), [spec, kept])

  // Which arrows get a circle and an arrowhead: the largest, wherever they sit in the chain.
  const marked = useMemo(() => {
    if (!terms) return { circles: [] as number[], arrows: [] as number[] }
    const rank = terms.radius.map((_, i) => i).sort((a, b) => terms.radius[b] - terms.radius[a])
    return {
      circles: rank.slice(0, MAX_CIRCLES).filter((i) => terms.radius[i] > 0.004),
      arrows: rank.slice(0, MAX_ARROWS).filter((i) => terms.radius[i] > 0.02),
    }
  }, [terms])

  // Player positions t = j / steps for j = 0, …, steps, so the last frame closes the curve. More steps at the same
  // frame rate turn the arrows more slowly, which a high magnification needs. A new step count keeps the current t.
  const steps = values.steps
  const pb = usePlayback(steps + 1, { fps: 60, loop: true })
  const { seek } = pb
  const shownAt = useRef({ frame: 0, steps })
  useEffect(() => {
    const last = shownAt.current
    if (last.steps !== steps) seek(Math.round((last.frame / last.steps) * steps))
    shownAt.current = { frame: pb.frame, steps }
  })
  const at = Math.min(pb.frame, steps)
  const t = at / steps

  // The chain at time t: c₀, then c₀ plus the running sums of c_k e^{2πikt} in chain order.
  const frame = useMemo(() => {
    if (!spec || !terms || !trace) return null
    const joints = epicycleJoints(spec, chain, t)
    const jx = joints.x
    const jy = joints.y
    const cx: number[] = []
    const cy: number[] = []
    for (const i of marked.circles) {
      const r = terms.radius[i]
      for (let a = 0; a <= 64; a++) {
        cx.push(jx[i] + r * Math.cos((2 * Math.PI * a) / 64))
        cy.push(jy[i] + r * Math.sin((2 * Math.PI * a) / 64))
      }
      cx.push(NaN)
      cy.push(NaN)
    }
    const arrows: Arrow[] = marked.arrows.map((i) => ({
      from: [jx[i], jy[i]],
      to: [jx[i + 1], jy[i + 1]],
      head: Math.min(8, 4 + 40 * terms.radius[i]),
    }))
    const upto = Math.round(t * FINE) + 1
    return {
      joints: { x: jx, y: jy },
      circles: { x: cx, y: cy },
      arrows,
      tip: [jx[jx.length - 1], jy[jy.length - 1]] as Pt,
      traced: { x: trace.x.slice(0, upto), y: trace.y.slice(0, upto) },
    }
  }, [spec, terms, trace, chain, marked, t])

  // The zoomed view, in coordinates relative to the pen, so its axes stay fixed while the pen moves. Every arrow's
  // circle that crosses the window is drawn, however small, as an arc fine enough to stay round at this scale.
  const half = RANGE[1] / values.zoom
  const zoomView = useMemo(() => {
    if (!values.zoomed || !frame || !terms || !trace) return null
    const [px, py] = frame.tip
    const jx = frame.joints.x
    const jy = frame.joints.y
    const cx: number[] = []
    const cy: number[] = []
    const arrows: Arrow[] = []
    for (let i = 0; i < terms.radius.length; i++) {
      const r = terms.radius[i]
      if (r < MIN_ZOOM_RADIUS * half) continue
      const ox = jx[i] - px
      const oy = jy[i] - py
      const d = Math.hypot(ox, oy)
      if (Math.abs(d - r) > 1.5 * half) continue
      // A whole circle when it fits in the window; otherwise the arc nearest the pen.
      const span = r < 1.5 * half ? Math.PI : Math.min(Math.PI, (3 * half) / r)
      const mid = Math.atan2(-oy, -ox)
      for (let a = 0; a <= ARC_POINTS; a++) {
        const th = mid - span + (2 * span * a) / ARC_POINTS
        cx.push(ox + r * Math.cos(th))
        cy.push(oy + r * Math.sin(th))
      }
      cx.push(NaN)
      cy.push(NaN)
      if (r > half / 12 && arrows.length < MAX_ARROWS)
        arrows.push({ from: [ox, oy], to: [jx[i + 1] - px, jy[i + 1] - py], head: 6 })
    }
    // The last stretch of the traced curve, long enough to cross the window, evaluated exactly at fine t.
    let vx = 0
    let vy = 0
    for (let i = 0; i < chain.length; i++) {
      const w = terms.freq[i]
      const a = w * t
      const [cr, ci] = [terms.re[i], terms.im[i]]
      vx += -w * (cr * Math.sin(a) + ci * Math.cos(a))
      vy += w * (cr * Math.cos(a) - ci * Math.sin(a))
    }
    const speed = Math.hypot(vx, vy)
    const span = Math.min(t, speed > 0 ? (4 * half) / speed : t)
    const tx: number[] = []
    const ty: number[] = []
    for (let j = 0; j <= ZOOM_TRACE_POINTS; j++) {
      const s = t - span + (span * j) / ZOOM_TRACE_POINTS
      let x = 0
      let y = 0
      for (let i = 0; i < chain.length; i++) {
        const a = terms.freq[i] * s
        x += terms.re[i] * Math.cos(a) - terms.im[i] * Math.sin(a)
        y += terms.re[i] * Math.sin(a) + terms.im[i] * Math.cos(a)
      }
      tx.push(x + jx[0] - px)
      ty.push(y + jy[0] - py)
    }
    const coarse = frame.traced
    const before = coarse.x.length - Math.ceil(span * FINE) - 1
    return {
      circles: { x: cx, y: cy },
      arrows,
      joints: { x: jx.map((v) => v - px), y: jy.map((v) => v - py) },
      // The traced line ends exactly at the pen, not at the nearest point of its grid.
      traced: {
        x: [...coarse.x.slice(0, Math.max(0, before)).map((v) => v - px), ...tx],
        y: [...coarse.y.slice(0, Math.max(0, before)).map((v) => v - py), ...ty],
      },
      target: path
        ? { x: [...path.x, path.x[0]].map((v) => v - px), y: [...path.y, path.y[0]].map((v) => v - py) }
        : null,
      window: {
        x: [px - half, px + half, px + half, px - half, px - half],
        y: [py - half, py - half, py + half, py + half, py - half],
      },
    }
  }, [values.zoomed, frame, terms, trace, half, path, chain, t])

  const finish = (points: Pt[] | null) => {
    setStroke(null)
    if (!points || points.length < 4) return
    let length = 0
    for (let i = 1; i < points.length; i++)
      length += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
    if (length < 0.2) return
    setDrawn(toPath(freehandPath(points, N)))
    seek(0)
  }
  const clamp = (v: number) => Math.min(RANGE[1], Math.max(RANGE[0], v))
  const drawing = source === 'draw'
  const extend = (p: readonly [number, number]) => {
    const q: Pt = [clamp(p[0]), clamp(p[1])]
    setStroke((s) => (s ? [...s, q] : [q]))
  }

  const energyKept = spec && spec.energy > 0 ? kept.reduce((a, b) => a + spec.magnitude[b] ** 2, 0) / spec.energy : 0
  // The cut-off on the spectrum: the smallest kept magnitude. Dragging it keeps every coefficient at least that large.
  const cutoff = spec && kept.length ? spec.magnitude[kept[kept.length - 1]] : 1
  // A log axis from four decades below the largest coefficient, at whole powers of ten.
  const top = spec ? 10 ** Math.ceil(Math.log10(spec.magnitude[spec.byMagnitude[0]] || 1)) : 1
  const floor = top * 1e-5
  const dots = useMemo(() => {
    if (!spec) return null
    const keptSet = new Set(kept)
    const on = { x: [] as number[], y: [] as number[] }
    const off = { x: [] as number[], y: [] as number[] }
    for (const b of spec.byMagnitude) {
      if (spec.magnitude[b] < floor) continue
      const side = keptSet.has(b) ? on : off
      side.x.push(spec.k[b])
      side.y.push(spec.magnitude[b])
    }
    return { on, off }
  }, [spec, kept, floor])
  const setCut = (y: number) => {
    if (!spec) return
    const K = Math.max(1, spec.byMagnitude.filter((b) => spec.magnitude[b] >= y).length)
    if (values.keep === 'count') set({ terms: K })
    else {
      const e = spec.byMagnitude.slice(0, K).reduce((a, b) => a + spec.magnitude[b] ** 2, 0) / spec.energy
      set({ energy: Math.min(99.999, Math.max(0.1, Number((100 * e).toFixed(3)))) })
    }
  }

  // The frequency axis spans the coefficients the log axis shows, not all N bins, most of which are below its floor.
  const kmax = useMemo(() => {
    if (!dots) return 64
    const m = Math.max(32, ...dots.on.x.map(Math.abs), ...dots.off.x.map(Math.abs))
    return Math.min(N / 2, 2 ** Math.ceil(Math.log2(m)))
  }, [dots])

  // While the reader draws, only the stroke is shown.
  const shown = stroke ? null : frame

  const main = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (path && values.target)
        layers.push(
          lines([
            {
              name: 'target',
              x: [...path.x, path.x[0]],
              y: [...path.y, path.y[0]],
              colour: tk.muted,
              width: 1.5,
              opacity: 0.7,
            },
          ]),
        )
      if (shown) {
        if (values.circles)
          layers.push(
            lines([
              { name: 'circles', x: shown.circles.x, y: shown.circles.y, colour: tk.tab0, width: 0.75, opacity: 0.45 },
            ]),
          )
        layers.push(lines([{ name: 'chain', x: shown.joints.x, y: shown.joints.y, colour: tk.fg, width: 1 }]))
        layers.push(...arrowLayers(shown.arrows, tk))
        layers.push(lines([{ name: 'traced', x: shown.traced.x, y: shown.traced.y, colour: tk.tab0, width: 2 }]))
        if (!drawing)
          layers.push(points([{ name: 'pen', x: [shown.tip[0]], y: [shown.tip[1]], colour: tk.fg, size: 7 }]))
        if (zoomView)
          layers.push(
            lines([
              {
                name: 'zoom window',
                x: zoomView.window.x,
                y: zoomView.window.y,
                colour: tk.fg,
                dash: 'dashed',
                width: 1,
              },
            ]),
          )
      }
      if (stroke)
        layers.push(
          lines([
            { name: 'stroke', x: stroke.map((p) => p[0]), y: stroke.map((p) => p[1]), colour: tk.tab1, width: 2 },
          ]),
        )
      if (drawing && !drawn && !stroke)
        layers.push(
          points([
            {
              x: [0],
              y: [0],
              labels: ['press and drag to draw'],
              labelPosition: 'inside',
              labelColour: tk.fg,
              symbol: 'none',
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: '$\\mathrm{Re}\\, z$', limits: RANGE },
        y: { label: '$\\mathrm{Im}\\, z$', limits: RANGE },
      })
    },
    [path, values.target, values.circles, shown, drawing, zoomView, stroke, drawn, tk],
  )

  const zoomed = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (zoomView) {
        if (values.target && zoomView.target)
          layers.push(
            lines([
              {
                name: 'target',
                x: zoomView.target.x,
                y: zoomView.target.y,
                colour: tk.muted,
                width: 1.5,
                opacity: 0.7,
              },
            ]),
          )
        if (values.circles)
          layers.push(
            lines([
              {
                name: 'circles',
                x: zoomView.circles.x,
                y: zoomView.circles.y,
                colour: tk.tab0,
                width: 0.75,
                opacity: 0.45,
              },
            ]),
          )
        layers.push(lines([{ name: 'chain', x: zoomView.joints.x, y: zoomView.joints.y, colour: tk.fg, width: 1 }]))
        layers.push(...arrowLayers(zoomView.arrows, tk))
        layers.push(lines([{ name: 'traced', x: zoomView.traced.x, y: zoomView.traced.y, colour: tk.tab0, width: 2 }]))
        layers.push(points([{ name: 'pen', x: [0], y: [0], colour: tk.fg, size: 7 }]))
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: '$\\mathrm{Re}\\, z$ − pen', limits: [-half, half] },
        y: { label: '$\\mathrm{Im}\\, z$ − pen', limits: [-half, half] },
      })
    },
    [zoomView, values.target, values.circles, half, tk],
  )

  const strip = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (dots && dots.off.x.length > 0)
        layers.push(
          points([{ name: 'dropped', x: dots.off.x, y: dots.off.y, colour: tk.muted, size: 4, outline: false }]),
        )
      if (dots && dots.on.x.length > 0)
        layers.push(points([{ name: 'kept', x: dots.on.x, y: dots.on.y, colour: tk.tab0, size: 5 }]))
      return cartesian(layers, {
        figure: fig,
        legend: false,
        x: { label: 'frequency $k$ (turns per cycle)', limits: [-kmax, kmax] },
        y: { label: '$|c_k|$', scale: 'log', limits: [floor, top] },
      })
    },
    [dots, kmax, floor, top, tk],
  )

  const credit =
    source === 'type'
      ? `${font.label}, traced from the rendered font`
      : shapeId
        ? SHAPES.find((s) => s.id === shapeId)?.credit
        : 'your drawing'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Drawing with rotating arrows"
      playback={pb}
      controls={
        <>
          <div className="w-full">
            <Player controller={pb} stamp={(p) => `$t$ = ${(p / steps).toFixed(steps > 5000 ? 5 : 3)}`} />
          </div>
          <Select
            width="auto"
            label="shape"
            value={values.source}
            options={SOURCES}
            onChange={(v) => set({ source: v })}
          />
          {source === 'type' && (
            <>
              <Select label="character" value={values.char} options={CHARS} onChange={(v) => set({ char: v })} />
              <Select
                width="auto"
                label="font"
                value={values.font}
                options={FONTS}
                onChange={(v) => set({ font: v })}
              />
            </>
          )}
          {source === 'icons' && (
            <Select
              label="icon"
              value={values.icons}
              options={optionsOf('icons')}
              onChange={(v) => set({ icons: v })}
            />
          )}
          {source === 'drawings' && (
            <Select
              label="drawing"
              value={values.drawings}
              options={optionsOf('drawings')}
              onChange={(v) => set({ drawings: v })}
            />
          )}
          {source === 'curves' && (
            <Select
              label="curve"
              value={values.curves}
              options={optionsOf('curves')}
              onChange={(v) => set({ curves: v })}
            />
          )}
          <Choice label="keep" value={values.keep} options={KEEPS} onChange={(v) => set({ keep: v })} />
          {values.keep === 'count' ? (
            <NumberField
              label="terms $K$"
              value={values.terms}
              onChange={(v) => set({ terms: v })}
              min={1}
              max={N - 1}
              step={1}
              integer
            />
          ) : (
            <NumberField
              label="energy kept, %"
              value={values.energy}
              onChange={(v) => set({ energy: v })}
              min={0.001}
              max={99.999}
              ladder={[50, 90, 99, 99.5, 99.9, 99.99]}
            />
          )}
          <Select
            width="auto"
            label="arrow order"
            value={values.order}
            options={ORDERS}
            onChange={(v) => set({ order: v })}
          />
          {values.order === 'random' && (
            <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
          )}
          <Toggle label="target" value={values.target} onChange={(v) => set({ target: v })} />
          <Toggle label="circles" value={values.circles} onChange={(v) => set({ circles: v })} />
          <Toggle label="zoom on the pen" value={values.zoomed} onChange={(v) => set({ zoomed: v })} />
          {values.zoomed && (
            <NumberField
              label="magnification"
              value={values.zoom}
              onChange={(v) => set({ zoom: v })}
              min={10}
              max={1000}
              log
              ladder={[10, 30, 100, 300, 1000]}
              format={(v) => `${formatNumber(v)}×`}
            />
          )}
          <NumberField
            label="time steps per cycle"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={64}
            max={65536}
            integer
            log
            ladder={[256, 512, 2048, 8192, 32768, 65536]}
          />
        </>
      }
      readouts={[
        { label: 'terms $K$', value: kept.length },
        { label: 'energy kept', value: `${formatNumber(100 * energyKept)}%` },
        { label: 'RMS error / RMS radius', value: `${formatNumber(100 * Math.sqrt(Math.max(0, 1 - energyKept)))}%` },
        {
          label: 'highest $|k|$ kept',
          value: spec && kept.length ? Math.max(...kept.map((b) => Math.abs(spec.k[b]))) : '–',
        },
        { label: 'source', value: credit ?? '–' },
      ]}
      caption={
        'Each kept coefficient $c_k$ is an arrow of length $|c_k|$ that turns $k$ times per cycle, anticlockwise for $k > 0$ and clockwise for $k < 0$. The arrows are chained tip to tail from the centroid $c_0$, and the last tip draws the partial sum (blue) over the target shape (grey); the thin blue circles are the paths the arrow tips ride on. With “zoom on the pen”, the right plot follows the pen at the chosen magnification (10× to 1000×, typed or stepped) and shows every circle that passes through its window, so the small fast arrows near the tip become visible; the dashed box on the left marks the window. Play or scrub $t$; more time steps per cycle play the same cycle more slowly, for high magnifications. Changing the arrow order changes the chain but not the curve, because addition commutes. With “draw your own”, press and drag on the upper plot to draw one stroke; on release it is closed with a straight segment, resampled by arc length, centred and redrawn. On the spectrum below, drag the green cut-off line to keep every coefficient above it (blue dots are kept, grey ones dropped). Icons are from Lucide (ISC licence).'
      }
    >
      <div className="flex flex-col gap-2">
        {/* Two square plots, each half the width; their height follows their width, so the figure grows to fit. */}
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            square
            build={main}
            overlay={drawing ? <StrokeTool onPoint={extend} onDone={() => finish(stroke)} /> : undefined}
          />
          {zoomView && !stroke && <ResponsiveChart className="min-w-0" square build={zoomed} />}
        </div>
        <ResponsiveChart
          aspect={4}
          narrowAspect={2}
          narrowBelow={640}
          build={strip}
          overlay={
            spec ? (
              <DraggableLine
                colour={tk.tab2}
                axis="y"
                value={cutoff}
                onChange={setCut}
                min={floor}
                max={top}
                label="cut-off"
              />
            ) : undefined
          }
        />
      </div>
    </FigureFrame>
  )
}
