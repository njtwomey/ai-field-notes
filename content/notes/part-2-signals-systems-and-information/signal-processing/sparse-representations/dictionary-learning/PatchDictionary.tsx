import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, type Layer, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ksvdAlgorithm, modAlgorithm, sparseEncode } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, toArray, transpose } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import palette from '@design/palette.json'
import {
  dctDictionary,
  fromTiles,
  imageRows,
  makeImage,
  mosaic,
  mosaicColumns,
  P,
  tiles,
  trainingPatches,
  W,
} from './patches'

const TRAIN = 300
const T = W / P
const IMAGE = makeImage()
const TILES = tiles(IMAGE)
const DCT = dctDictionary()
const PIXELS = Array.from({ length: W }, (_, i) => i + 0.5)
/** The tiles as rows, one per tile (omai codes signals given as rows over atoms given as rows). */
const TILE_ROWS = transpose(TILES.Y)

type Update = 'ksvd' | 'mod'
const UPDATES: { value: Update; label: string }[] = [
  { value: 'ksvd', label: 'K-SVD' },
  { value: 'mod', label: 'method of optimal directions' },
]

type Box = { from: [number, number]; to: [number, number] }

/** The four sides of the rectangle from (x0, y0) to (x1, y1). */
const box = (x0: number, y0: number, x1: number, y1: number): Box[] => [
  { from: [x0, y0], to: [x1, y0] },
  { from: [x1, y0], to: [x1, y1] },
  { from: [x1, y1], to: [x0, y1] },
  { from: [x0, y1], to: [x0, y0] },
]

/**
 * Charts draw y upwards and the images and mosaics are stored top row first, so rows are drawn flipped: row i of an
 * image of h rows sits at y = h − i (pixel centres at h − i − ½), and the row axis is labelled h − y.
 */
const flipRows = (rows: readonly number[][]) => [...rows].reverse()

/** Box sides as one curve, broken between sides by NaN, with y flipped by `flip`. */
const boxCurve = (boxes: readonly Box[], flip: (y: number) => number) => ({
  x: boxes.flatMap((b) => [b.from[0], b.to[0], b.to[0]]),
  y: boxes.flatMap((b) => [flip(b.from[1]), flip(b.to[1]), Number.NaN]),
})

const rmse = (img: Float64Array) => Math.sqrt(img.reduce((s, v, i) => s + (v - IMAGE[i]) ** 2, 0) / (W * W))

/** Code every tile over D (atoms as columns) with s atoms by orthogonal matching pursuit and rebuild the image. */
function reconstruct(D: number[][], s: number) {
  const codes = sparseEncode(TILE_ROWS, transpose(D), { algorithm: 'omp', nNonzeroCoefs: s })
  const X = toArray(transpose(codes)) as number[][]
  const img = fromTiles(D, X, TILES.means)
  return { X, img, rows: flipRows(imageRows(img)), error: rmse(img) }
}

/** The boxes around the atoms tile i uses, in a mosaic laid out in `order`. */
function usedBoxes(X: number[][], i: number, order: readonly number[]): Box[] {
  const cols = mosaicColumns(order.length)
  return order.flatMap((j, n) => {
    if (X[j][i] === 0) return []
    const x0 = (n % cols) * (P + 1) - 1
    const y0 = Math.floor(n / cols) * (P + 1) - 1
    return box(x0, y0, x0 + P + 1, y0 + P + 1)
  })
}

/** The size of the mosaic of k atoms in cells, and the cell centres along each axis. */
function mosaicGeometry(k: number) {
  const cols = mosaicColumns(k)
  const w = cols * (P + 1) - 1
  const h = Math.ceil(k / cols) * (P + 1) - 1
  return { w, h, cx: Array.from({ length: w }, (_, j) => j), cy: Array.from({ length: h }, (_, i) => i) }
}

/** The tile handle sits at the centres of the 6 × 6 tiles: 3, 9, …, 57 along each axis. */
const snapTile = (v: number) => Math.min(W - 3, Math.max(3, 3 + P * Math.round((v - 3) / P)))

const IMAGE_ROWS = flipRows(imageRows(IMAGE))
const DCT_ORDER = DCT[0].map((_, j) => j)
const DCT_MOSAIC = flipRows(mosaic(DCT, DCT_ORDER).z)
const DCT_GEOMETRY = mosaicGeometry(DCT[0].length)

export function PatchDictionary() {
  const tk = useTokens()
  const { values, set } = useParams({ k: 24, s: 2, update: 'ksvd' as Update, rounds: 12, start: 1, cx: 21, cy: 27 })
  const { k, s, update, rounds, start, cx, cy } = values

  const run = useMemo(() => {
    const { Y } = trainingPatches(IMAGE, TRAIN, new Generator(keyFromPath(0, start, 'patches')))
    // omai takes the patches and the atoms as rows; the initial atoms are k patches drawn with the start's key.
    const options = { key: keyFromPath(0, start), tol: 1e-6 }
    const X = transpose(Y)
    const alg = update === 'ksvd' ? ksvdAlgorithm(X, k, s, options) : modAlgorithm(X, k, s, options)
    const run = Array.from(iterate(alg, { maxSteps: rounds }), ({ state: st }) => st)
    const states = run.map((st) => ({
      D: toArray(transpose(fromStorage(st.dictionary, [k, P * P], 'float64'))) as number[][],
      objective: st.error ** 2 / 2,
    }))
    // Show the atoms in order of use at the end, most used first; K-SVD and MOD keep each atom's index across rounds.
    const code = run[run.length - 1].code
    const n = Y[0].length
    const use = Array.from({ length: k }, (_, j) => {
      let count = 0
      for (let i = 0; i < n; i++) if (code[i * k + j] !== 0) count += 1
      return count
    })
    const order = Array.from({ length: k }, (_, j) => j).sort((a, b) => use[b] - use[a] || a - b)
    return { states, order }
  }, [k, s, update, rounds, start])
  const { states, order } = run

  const key = `${k}|${s}|${update}|${rounds}|${start}`
  const playback = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const step = Math.min(playback.frame, states.length - 1)
  const current = states[step]

  const learnt = useMemo(() => reconstruct(current.D, s), [current, s])
  const dct = useMemo(() => reconstruct(DCT, s), [s])
  const learntMosaic = useMemo(() => flipRows(mosaic(current.D, order).z), [current, order])

  const tile = Math.min(T - 1, Math.floor(cy / P)) * T + Math.min(T - 1, Math.floor(cx / P))
  const tx = (tile % T) * P
  const ty = Math.floor(tile / T) * P
  const tileBox = useMemo(() => boxCurve(box(tx, ty, tx + P, ty + P), (y) => W - y), [tx, ty])
  const learntUsed = useMemo(() => usedBoxes(learnt.X, tile, order), [learnt, tile, order])
  const dctUsed = useMemo(() => usedBoxes(dct.X, tile, DCT_ORDER), [dct, tile])
  const curve = useMemo(() => ({ x: states.map((_, t) => t), y: states.map((st) => st.objective) }), [states])

  // The rasters are kept apart from the builds, so dragging the tile does not repaint them.
  const diverging = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
    [tk.mode],
  )
  const images = useMemo(
    () =>
      [IMAGE_ROWS, learnt.rows, dct.rows].map((rows, i) =>
        heatmap(rows, {
          x: PIXELS,
          y: PIXELS,
          smooth: 'cells',
          ramp: palette.sequential,
          range: [0, 1],
          colourBar: false,
          label: ['image', 'learnt', 'cosines'][i],
        }),
      ),
    [learnt, dct],
  )
  const learntGeometry = useMemo(() => mosaicGeometry(order.length), [order])
  const learntRaster = useMemo(
    () =>
      heatmap(learntMosaic, {
        x: learntGeometry.cx,
        y: learntGeometry.cy,
        smooth: 'cells',
        ramp: diverging,
        range: [-1, 1],
        colourBar: false,
        label: 'learnt atom',
      }),
    [learntMosaic, learntGeometry, diverging],
  )
  const dctRaster = useMemo(
    () =>
      heatmap(DCT_MOSAIC, {
        x: DCT_GEOMETRY.cx,
        y: DCT_GEOMETRY.cy,
        smooth: 'cells',
        ramp: diverging,
        range: [-1, 1],
        colourBar: false,
        label: 'cosine atom',
      }),
    [diverging],
  )

  const imageChart = useCallback(
    (fig: Figure, raster: Layer, title: string) =>
      cartesian([raster, lines([{ name: 'chosen tile', ...tileBox, colour: tk.fg, width: 2 }])], {
        figure: fig,
        title,
        legend: false,
        aspect: 'equal',
        x: { label: 'column', limits: [0, W] },
        y: { label: 'row', limits: [0, W], format: (v) => formatNumber(W - v) },
      }),
    [tileBox, tk],
  )
  const buildImage = useCallback((fig: Figure) => imageChart(fig, images[0], 'image'), [imageChart, images])
  const buildLearnt = useCallback(
    (fig: Figure) => imageChart(fig, images[1], `learnt, $s = ${s}$`),
    [imageChart, images, s],
  )
  const buildCosines = useCallback(
    (fig: Figure) => imageChart(fig, images[2], `cosines, $s = ${s}$`),
    [imageChart, images, s],
  )
  const mosaicChart = useCallback(
    (fig: Figure, raster: Layer, used: Box[], g: { w: number; h: number }, title: string) =>
      cartesian(
        [raster, lines([{ name: 'used by the tile', ...boxCurve(used, (y) => g.h - 1 - y), colour: tk.fg, width: 2 }])],
        {
          figure: fig,
          title,
          legend: false,
          aspect: 'equal',
          x: { format: () => '', limits: [-1.5, g.w + 0.5] },
          y: { format: () => '', limits: [-1.5, g.h + 0.5] },
        },
      ),
    [tk],
  )
  const buildLearntAtoms = useCallback(
    (fig: Figure) => mosaicChart(fig, learntRaster, learntUsed, learntGeometry, `learnt atoms (${order.length})`),
    [mosaicChart, learntRaster, learntUsed, learntGeometry, order],
  )
  const buildCosineAtoms = useCallback(
    (fig: Figure) => mosaicChart(fig, dctRaster, dctUsed, DCT_GEOMETRY, 'cosine atoms (35)'),
    [mosaicChart, dctRaster, dctUsed],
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
          title: 'training objective',
          legend: false,
          x: { label: 'round', limits: [0, Math.max(states.length - 1, 1)] },
          y: { label: '$\\frac{1}{2}\\|Y - DX\\|^2$', scale: 'log' },
        },
      ),
    [curve, step, states, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A dictionary learnt from image patches"
      caption={`Top: a 60 × 60 test image cut into 100 tiles of 6 × 6 pixels; each tile, less its mean, is coded with $s$ atoms by orthogonal matching pursuit and rebuilt, over the learnt dictionary and over the 35 non-constant atoms of the 2-D discrete cosine transform. Bottom: the atoms and the training objective by round. Each atom is scaled so that its entry of largest magnitude shows as +1 (red positive, blue negative), the learnt ones in order of use, most used first; boxes mark the atoms the chosen tile uses. The dictionary is trained on ${TRAIN} patches at random positions (flat patches skipped), starting from ${k} of them; play the rounds to watch noisy patches turn into edges at the angles of the image's shapes, stripes at the stripes' angle and period, and corners. Drag the point in the box on the left image to choose a tile. With the same $s$, the learnt dictionary rebuilds the image better than the cosine basis even when it has fewer atoms, because its atoms are cut to this image; the cosines are not, so a sharp edge spreads over many of them.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="atoms $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={8}
            max={48}
            integer
            ladder={[16, 24, 36, 48]}
          />
          <NumberField label="atoms per patch $s$" value={s} onChange={(v) => set({ s: v })} min={1} max={4} integer />
          <Select
            width="auto"
            label="dictionary update"
            value={update}
            onChange={(v) => set({ update: v })}
            options={UPDATES}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={40}
            integer
            ladder={[5, 12, 25]}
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
              stamp={(t) => (t === 0 ? 'initial: random patches' : `round ${t} of ${states.length - 1}`)}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'training objective', value: formatNumber(current.objective) },
        { label: 'RMS error, learnt', value: formatNumber(learnt.error) },
        { label: 'RMS error, cosines', value: formatNumber(dct.error) },
        { label: 'atoms used by the tile', value: String(learntUsed.length / 4) },
      ]}
    >
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <ResponsiveChart
          square
          build={buildImage}
          overlay={
            <DraggablePoints
              points={[[cx, W - cy]]}
              labels={['tile']}
              colour={tk.tab1}
              constrain={(p) => [snapTile(p[0]), snapTile(p[1])]}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ cx: p[0], cy: W - p[1] })
              }}
            />
          }
        />
        <ResponsiveChart square build={buildLearnt} />
        <ResponsiveChart square build={buildCosines} />
        <ResponsiveChart square build={buildLearntAtoms} />
        <ResponsiveChart square build={buildCosineAtoms} />
        <ResponsiveChart square build={buildObjective} />
      </div>
    </FigureFrame>
  )
}
