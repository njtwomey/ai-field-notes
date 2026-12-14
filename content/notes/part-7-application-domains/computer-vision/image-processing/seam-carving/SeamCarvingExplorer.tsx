import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, image, lines as lineLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useOverlay,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  H,
  MAX_INSERT,
  MAX_REMOVE,
  W,
  boxMask,
  carve,
  scaled,
  seamThrough,
  testImage,
  viewAt,
  type Box,
  type BoxMode,
  type Energy,
  type ImageId,
  type Sequence,
  type View,
} from './seam'

const EXTENT = W + MAX_INSERT
const ROWS = Array.from({ length: H }, (_, r) => r)
const DEFAULT_BOX: Box = { r0: 38, r1: 72, c0: 49, c1: 71 }

type Settings = { image: ImageId; energy: Energy; mode: BoxMode; box: Box }
const keyOf = (s: Settings) =>
  `${s.image}|${s.energy}|${s.mode}|${s.mode === 'off' ? '' : [s.box.r0, s.box.r1, s.box.c0, s.box.c1].join(',')}`

// Removal sequences by settings; each takes tens of milliseconds, so revisiting a setting is free.
const cache = new Map<string, Sequence>()
function sequenceFor(s: Settings): Sequence {
  const key = keyOf(s)
  let seq = cache.get(key)
  if (!seq) {
    if (cache.size > 24) cache.delete(cache.keys().next().value!)
    seq = carve(testImage(s.image), boxMask(s.box, s.mode), s.energy)
    cache.set(key, seq)
  }
  return seq
}

/** The column in the current image of the first pixel that came from original column `c` or later, in row `r`. */
function currentColumn(v: View, r: number, c: number): number {
  const row = v.src.subarray(r * v.width, (r + 1) * v.width)
  let x = 0
  while (x < v.width && row[x] < c) x++
  return x
}
/** The original column of the pixel at current column `x` in row `r`. */
const originalColumn = (v: View, r: number, x: number) =>
  v.src[r * v.width + Math.min(Math.max(Math.round(x), 0), v.width - 1)]
const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)

/** A path over an image in pixel coordinates (x = column, y = row with row 0 at the top), e.g. a seam. */
type ImageLine = { name: string; x: number[]; y: number[]; colour: string; dashed?: boolean }

const seamLine = (name: string, seam: ArrayLike<number>, colour: string, dashed = false): ImageLine => ({
  name,
  x: Array.from(seam),
  y: ROWS,
  colour,
  dashed,
})

/** RGB in [0, 1], three values per pixel row by row, as opaque RGBA bytes. */
function rgbPixels(rgb: ArrayLike<number>, width: number) {
  const rgba = new Uint8ClampedArray(width * H * 4)
  for (let i = 0; i < width * H; i++) {
    for (let k = 0; k < 3; k++) rgba[4 * i + k] = Math.round(255 * rgb[3 * i + k])
    rgba[4 * i + 3] = 255
  }
  return { width, height: H, rgba }
}

/** Pointer moves and leaves over an image, reported as the pixel (row, column) under the pointer. */
function PixelPointer({ onPixel }: { onPixel: (at: { r: number; c: number } | null) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="crosshair"
      onPointerMove={(e) => {
        const [x, y] = dataOf(e)
        onPixel({ r: H - 1 - Math.round(y), c: Math.round(x) })
      }}
      onPointerLeave={() => onPixel(null)}
    />
  )
}

type ImageViewProps = {
  width: number
  rgb?: ArrayLike<number>
  values?: ArrayLike<number>
  scale?: 'sequential' | 'diverging'
  range?: [number, number]
  lines?: ImageLine[]
  overlay?: ReactNode
  ariaLabel: string
}

/**
 * An image of H rows on bare pixel axes, row 0 at the top, with paths and tools over it. The chart's y runs upwards, so
 * row r sits at y = H − 1 − r. Every panel spans EXTENT columns, so images of different widths share one pixel size.
 */
function ImageView({ width, rgb, values, scale = 'sequential', range, lines, overlay, ariaLabel }: ImageViewProps) {
  const tk = useTokens()
  const base = useMemo(() => {
    if (rgb) return image(rgbPixels(rgb, width), { x: [-0.5, width - 0.5], y: [-0.5, H - 0.5] })
    // heatmap rows run from the bottom, so the top image row goes last.
    const rows = Array.from({ length: H }, (_, k) => {
      const r = H - 1 - k
      return Array.from({ length: width }, (_, c) => values?.[r * width + c] ?? NaN)
    })
    const diverging = scale === 'diverging'
    return heatmap(rows, {
      x: [0, width - 1],
      y: [0, H - 1],
      smooth: 'cells',
      ramp: diverging
        ? [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive]
        : palette.sequential,
      ...(range ? { range } : {}),
      ...(diverging ? { centre: 0 } : {}),
      colourBar: false,
    })
  }, [rgb, values, width, scale, range, tk.mode])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          base,
          ...(lines?.length
            ? [
                lineLayer(
                  lines.map((l) => ({
                    name: l.name,
                    x: l.x,
                    y: l.y.map((r) => H - 1 - r),
                    colour: l.colour,
                    width: 2,
                    ...(l.dashed ? { dash: 'dashed' as const } : {}),
                  })),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          tooltip: false,
          x: { show: false, splitLine: false, limits: [-0.5, EXTENT - 0.5] },
          y: { show: false, splitLine: false, limits: [-0.5, H - 0.5] },
        },
      ),
    [base, lines],
  )
  return <ResponsiveChart aspect={EXTENT / H} label={ariaLabel} build={build} overlay={overlay} />
}

function Panel({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-xs text-muted-foreground">{title}</span>
      {children}
    </div>
  )
}

const IMAGES: { value: ImageId; label: string }[] = [
  { value: 'landscape', label: 'landscape' },
  { value: 'shapes', label: 'shapes' },
  { value: 'checkerboard', label: 'checkerboard' },
  { value: 'text', label: 'text' },
  { value: 'line', label: 'straight line' },
]
const ENERGIES: { value: Energy; label: string }[] = [
  { value: 'backward', label: 'backward' },
  { value: 'forward', label: 'forward' },
]
const BOX_MODES: { value: BoxMode; label: string }[] = [
  { value: 'off', label: 'off' },
  { value: 'protect', label: 'protect' },
  { value: 'remove', label: 'remove' },
]
const widthText = (v: number) =>
  v < W ? `${v} px (${W - v} removed)` : v > W ? `${v} px (${v - W} inserted)` : `${v} px (original)`

/** Seam carving on generated images, with the energy map and the cumulative cost M of the image being carved. */
export function SeamCarvingExplorer() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    width: 90,
    image: 'landscape' as ImageId,
    energy: 'backward' as Energy,
    mode: 'off' as BoxMode,
    compare: true as boolean,
  })
  // The box as drawn while dragging, and the box the removal sequence uses, committed when the drag ends.
  const [box, setBox] = useState<Box>(DEFAULT_BOX)
  const [committed, setCommitted] = useState<Box>(DEFAULT_BOX)
  const draft = useRef(box)
  const dragging = useRef(-1)
  const [hover, setHover] = useState<{ r: number; c: number; panel: 'image' | 'energy' | 'cost' } | null>(null)

  const wanted: Settings = { image: state.image, energy: state.energy, mode: state.mode, box: committed }
  const key = keyOf(wanted)
  const [ready, setReady] = useState(() => ({ key, seq: sequenceFor(wanted) }))
  const busy = ready.key !== key
  useEffect(() => {
    if (!busy) return
    const settings: Settings = { image: state.image, energy: state.energy, mode: state.mode, box: committed }
    // Wait a frame so "recomputing…" can paint before the carving blocks the main thread.
    const id = setTimeout(() => setReady({ key, seq: sequenceFor(settings) }), 16)
    return () => clearTimeout(id)
  }, [busy, key, state.image, state.energy, state.mode, committed])

  const seq = ready.seq
  const w = state.width
  const view = useMemo(() => viewAt(seq, w), [seq, w])
  const plain = useMemo(() => (state.compare ? scaled(seq.rgb, w) : null), [state.compare, seq, w])

  const at = hover && hover.r >= 0 && hover.r < H && hover.c >= 0 && hover.c < view.width ? hover : null
  const [atR, atC] = at ? [at.r, at.c] : [-1, -1]
  const through = useMemo(() => (atR >= 0 ? seamThrough(view, atR, atC) : null), [view, atR, atC])

  // Where the box sits in the current image: measured along its middle row.
  const mid = Math.round((box.r0 + box.r1) / 2)
  const left = currentColumn(view, mid, box.c0) - 0.5
  const right = currentColumn(view, mid, box.c1 + 1) - 0.5
  const top = box.r0 - 0.5
  const bottom = box.r1 + 0.5

  const lines = useMemo(() => {
    const out: ImageLine[] = [seamLine('next seam', view.seam, tk.tab1)]
    if (through) out.push(seamLine('seam through pixel', through.seam, tk.fg, true))
    return out
  }, [view, through, tk])
  const imageLines = useMemo(
    () =>
      state.mode === 'off'
        ? lines
        : [
            ...lines,
            {
              name: 'box',
              x: [left, right, right, left, left],
              y: [top, top, bottom, bottom, top],
              colour: state.mode === 'protect' ? tk.tab2 : tk.tab7,
            },
          ],
    [lines, state.mode, left, right, top, bottom, tk],
  )

  const setDraft = (next: Box) => {
    draft.current = next
    setBox(next)
  }
  // A drag commits as it ends; a keyboard move commits once the keys rest.
  useEffect(() => {
    const id = setTimeout(() => setCommitted(draft.current), 400)
    return () => clearTimeout(id)
  }, [box])

  const moveCentre = ([x, y]: readonly number[]) => {
    const b = draft.current
    const hw = (b.c1 - b.c0) / 2
    const hh = (b.r1 - b.r0) / 2
    const row = H - 1 - y
    const r = clamp(Math.round(row), 0, H - 1)
    const c0 = clamp(Math.round(originalColumn(view, r, x) - hw), 0, W - 1 - (b.c1 - b.c0))
    const r0 = clamp(Math.round(row - hh), 0, H - 1 - (b.r1 - b.r0))
    setDraft({ r0, r1: r0 + b.r1 - b.r0, c0, c1: c0 + b.c1 - b.c0 })
  }
  const moveCorner = ([x, y]: readonly number[]) => {
    const b = draft.current
    const row = H - 1 - y
    const r = clamp(Math.round(row), 0, H - 1)
    const c1 = clamp(originalColumn(view, r, x - 0.5), b.c0 + 3, W - 1)
    const r1 = clamp(Math.round(row - 0.5), b.r0 + 3, H - 1)
    setDraft({ ...b, r1, c1 })
  }

  const widthLine = (
    <DraggableLine
      colour={tk.tab0}
      axis="x"
      value={w - 0.5}
      onChange={(x) => set({ width: clamp(Math.round(x + 0.5), W - MAX_REMOVE, W + MAX_INSERT) })}
      min={W - MAX_REMOVE - 0.5}
      max={W + MAX_INSERT - 0.5}
      label="width"
    />
  )
  const boxHandles: [number, number][] = [
    [(left + right) / 2, H - 1 - (top + bottom) / 2],
    [right, H - 1 - bottom],
  ]

  const k = w - W
  const M = view.fields.M
  const parents =
    at && at.r > 0
      ? [-1, 0, 1].map((d) => {
          const c = at.c + d
          const chosen = view.fields.parent[at.r * view.width + at.c] === d
          const value = c >= 0 && c < view.width ? formatNumber(M[(at.r - 1) * view.width + c]) : '–'
          return (
            <span key={d} className={chosen ? 'font-semibold underline' : 'opacity-70'}>
              {value}
              {d < 1 ? ' · ' : ''}
            </span>
          )
        })
      : null

  const pointer = (panel: 'image' | 'energy' | 'cost') => (
    <PixelPointer onPixel={(p) => setHover(p ? { ...p, panel } : null)} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Seam carving an image"
      caption={
        <>
          Drag the dashed line at the image's right edge, or use the slider, to set the width. Left of the original 128
          pixels removes seams; right of it inserts them. The orange path is the next seam to remove, drawn over the
          image and over the cumulative cost M. Plain scaling to the same width squashes every object; carving keeps the
          trees and house intact and removes sky and grass. With the box on, drag its centre to move it and its corner
          to resize it: protect adds energy so seams avoid it, remove subtracts energy so seams pass through it and
          delete the object. The checkerboard, text and line images have no empty region to remove, so their structure
          breaks and the line bends. Hover a pixel to see the cheapest seam through it and, on M, the three parents it
          chose between.
        </>
      }
      controls={
        <>
          <NumberField
            label="width"
            value={w}
            onChange={(v) => set({ width: v })}
            min={W - MAX_REMOVE}
            max={W + MAX_INSERT}
            step={1}
            integer
            format={widthText}
            draftText={(v) => String(v)}
          />
          <Select label="image" value={state.image} options={IMAGES} onChange={(v) => set({ image: v })} />
          <Choice label="energy" value={state.energy} options={ENERGIES} onChange={(v) => set({ energy: v })} />
          <Choice label="box" value={state.mode} options={BOX_MODES} onChange={(v) => set({ mode: v })} />
          <Toggle label="compare with plain scaling" value={state.compare} onChange={(v) => set({ compare: v })} />
        </>
      }
      readouts={[
        { label: 'width', value: `${w} px` },
        { label: k < 0 ? 'seams removed' : 'seams inserted', value: String(Math.abs(k)) },
        { label: "next seam's energy", value: formatNumber(view.cost) },
        ...(at
          ? [
              { label: 'pixel (row, column)', value: `(${at.r}, ${at.c})` },
              { label: 'M', value: formatNumber(M[at.r * view.width + at.c]) },
            ]
          : []),
        ...(at && at.panel === 'cost' && parents ? [{ label: 'parents M', value: parents }] : []),
        ...(through ? [{ label: 'cheapest seam through it', value: formatNumber(through.cost) }] : []),
        ...(busy ? [{ label: 'status', value: 'recomputing…' }] : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <Panel title="Seam-carved image">
          <ImageView
            width={view.width}
            rgb={view.rgb}
            lines={imageLines}
            ariaLabel="Seam-carved image with the next seam and a draggable right edge"
            overlay={
              <>
                {pointer('image')}
                {widthLine}
                {state.mode !== 'off' && (
                  <DraggablePoints
                    points={boxHandles}
                    colour={state.mode === 'protect' ? tk.tab2 : tk.tab7}
                    labels={['box centre', 'box corner']}
                    onActive={(i) => {
                      dragging.current = i
                      if (i < 0) setCommitted(draft.current)
                    }}
                    onChange={(pts) => {
                      // The handle that moved: the one being dragged, or else the one whose position changed.
                      const i =
                        dragging.current >= 0
                          ? dragging.current
                          : pts.findIndex((p, j) => p[0] !== boxHandles[j][0] || p[1] !== boxHandles[j][1])
                      if (i === 0) moveCentre(pts[0])
                      else if (i === 1) moveCorner(pts[1])
                    }}
                  />
                )}
              </>
            }
          />
        </Panel>
        {plain && (
          <Panel title="Plain scaling to the same width">
            <ImageView
              width={w}
              rgb={plain}
              overlay={widthLine}
              ariaLabel="The original image scaled to the same width"
            />
          </Panel>
        )}
        <Panel
          title={
            state.energy === 'backward' ? (
              'Energy e (gradient magnitude)'
            ) : (
              <>
                Forward cost of a straight-down step, C<sub>U</sub>
              </>
            )
          }
        >
          <ImageView
            width={view.width}
            values={view.shown}
            scale={state.mode === 'remove' ? 'diverging' : 'sequential'}
            range={seq.shownRange}
            lines={lines}
            overlay={pointer('energy')}
            ariaLabel="Energy map of the current image"
          />
        </Panel>
        <Panel title="Cumulative minimum cost M">
          <ImageView
            width={view.width}
            values={M}
            range={seq.costRange}
            lines={lines}
            overlay={pointer('cost')}
            ariaLabel="Cumulative minimum cost M with the next seam"
          />
        </Panel>
      </div>
    </FigureFrame>
  )
}
