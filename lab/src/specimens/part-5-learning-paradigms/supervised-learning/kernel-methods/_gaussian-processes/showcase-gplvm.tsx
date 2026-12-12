import { fontGlyphs, fontInstances, fonts, FONT_CAP_HEIGHT, FONT_CLASSES } from 'omai-engine/datasets/outlines'
import { maternKernel, rbfKernel, type Kernel } from 'omai-engine/kernels'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NearestHover,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Play, RotateCcw } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { slot } from '@lab/kit/plot/data'
import { gplvmFit, gplvmModel, gplvmProblem, type GplvmState } from './gplvm'

const f3 = (v: number) => formatNumber(Number(v.toPrecision(3)))

const WORDS = ['GPLVM', 'A', 'G', 'R', 'HAMBURG', 'ABCDEFGHIJLMNOPRSTUVXYZ'] as const
type Word = (typeof WORDS)[number]
const KERNELS: Record<string, () => Kernel> = {
  RBF: () => rbfKernel({ lengthScale: 1 }),
  'Matérn 5/2': () => maternKernel({ nu: 2.5, lengthScale: 1 }),
  'Matérn 3/2': () => maternKernel({ nu: 1.5, lengthScale: 1 }),
}
const KERNEL_NAMES = Object.keys(KERNELS)
type Mode = 'point' | 'path'

/** L-BFGS steps per press of "fit". */
const FIT_STEPS = 150
/** The most steps a fit may take in all (the optimiser's budget). */
const MAX_STEPS = 6000
/** Work per animation frame while fitting, so the page keeps painting. */
const FRAME_BUDGET_MS = 12
/** Cells per side of the predictive-sd background; it is redrawn only when the fit is not running. */
const GRID = 36
const CLASS_NAMES = Object.fromEntries(FONT_CLASSES.map((c, i) => [String(i), c]))
/** The gap after each glyph's rightmost point, in font units (the outlines carry no advance widths). */
const SPACING = 70
const BUTTON =
  'inline-flex h-8 items-center gap-1.5 rounded-md border border-border px-3 text-sm font-medium hover:bg-muted disabled:opacity-50'

type Vec2 = [number, number]

// ── Drawing glyphs: an SVG path per contour, set along a line ───────────────────────────────────────────────────────

/** Where each character of a word sits in a font dataset's row: its samples per contour and its first column. */
type Layout = { contours: readonly number[]; offset: number }

function layoutOf(word: string): Layout[] {
  const byChar = new Map(fontGlyphs().map((g) => [g.char, g]))
  let offset = 0
  return [...word].map((c) => {
    const contours = byChar.get(c)?.contours ?? []
    const out = { contours, offset }
    offset += 2 * contours.reduce((a, b) => a + b, 0)
    return out
  })
}

/** SVG path data of a word set from one font row (font units, y up; the SVG flips it). */
function wordPath(row: ArrayLike<number>, layout: readonly Layout[]): { d: string; width: number } {
  let x0 = 0
  const parts: string[] = []
  for (const g of layout) {
    let at = g.offset
    let right = 0
    for (const m of g.contours) {
      let s = ''
      for (let k = 0; k < m; k++) {
        const x = row[at + 2 * k]
        right = Math.max(right, x)
        s += `${k === 0 ? 'M' : 'L'}${(x + x0).toFixed(1)} ${(-row[at + 2 * k + 1]).toFixed(1)}`
      }
      parts.push(s + 'Z')
      at += 2 * m
    }
    x0 += right + SPACING
  }
  return { d: parts.join(''), width: Math.max(x0 - SPACING, 1) }
}

function GlyphWord({
  row,
  layout,
  label,
  strong,
  large = strong,
}: {
  row: ArrayLike<number>
  layout: readonly Layout[]
  label: string
  /** Ink rather than muted: a font the GPLVM draws, not a real one beside it. */
  strong?: boolean
  /** Twice the height (default: when strong). */
  large?: boolean
}) {
  const { d, width } = wordPath(row, layout)
  const cap = FONT_CAP_HEIGHT
  const pad = 0.25 * cap
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <svg
        viewBox={`${-pad} ${-cap - pad} ${width + 2 * pad} ${cap + 2 * pad + 0.25 * cap}`}
        className={large ? 'h-24 w-full' : 'h-12 w-full'}
        preserveAspectRatio="xMinYMid meet"
        role="img"
        aria-label={label}
      >
        <path d={d} fillRule="evenodd" className={strong ? 'fill-foreground' : 'fill-muted-foreground'} />
      </svg>
      <div className="truncate text-xs text-muted-foreground">{label}</div>
    </div>
  )
}

// ── The figure ──────────────────────────────────────────────────────────────────────────────────────────────────────

/** One pinned latent point: at a real font's latent position (it moves with the fit) or wherever it was dropped. */
type Pin = { font: number } | { at: Vec2 }

export function GplvmFonts() {
  const { values: v, set } = useParams({ word: 'GPLVM' as Word, kernel: 'RBF', mode: 'point' as Mode, count: 6 })
  // A new dataset or kernel is a new problem: the body remounts, so the fit, the player and the latent point start over.
  return (
    <GplvmBody
      key={`${v.word}:${v.kernel}`}
      word={v.word}
      kernelName={v.kernel}
      mode={v.mode}
      count={v.count}
      controls={
        <>
          <ControlPanel title="1 · data and kernel" columns={2}>
            <Select label="characters" value={v.word} options={WORDS} onChange={(x) => set({ word: x })} />
            <Select label="kernel" value={v.kernel} options={KERNEL_NAMES} onChange={(x) => set({ kernel: x })} />
          </ControlPanel>
          <ControlPanel title="2 · explore the latent space" columns={2}>
            <Select
              label="show"
              value={v.mode}
              options={['point', 'path'] as const}
              onChange={(x) => set({ mode: x })}
            />
            {v.mode === 'path' && (
              <NumberField
                label="fonts along the path"
                value={v.count}
                onChange={(x) => set({ count: x })}
                min={3}
                max={12}
                step={1}
                integer
              />
            )}
          </ControlPanel>
        </>
      }
    />
  )
}

function GplvmBody({
  word,
  kernelName,
  mode,
  count,
  controls,
}: {
  word: Word
  kernelName: string
  mode: Mode
  count: number
  controls: ReactNode
}) {
  const t = useTokens()
  const ds = useMemo(() => fonts({ chars: word }), [word])
  const info = useMemo(() => fontInstances(), [])
  const names = useMemo(() => info.map((f) => `${f.family} ${f.style}`), [info])
  const layout = useMemo(() => layoutOf(word), [word])
  const problem = useMemo(
    () => gplvmProblem(ds.x, { kernel: (KERNELS[kernelName] ?? KERNELS.RBF)() }),
    [ds, kernelName],
  )
  const n = problem.n

  // ── The fit: states from PCA (step 0), grown a few L-BFGS steps per animation frame ──
  const fresh = () => {
    const stream = gplvmFit(problem, MAX_STEPS)
    const first = stream.next()
    return { stream, states: first.done ? [] : [first.value] }
  }
  const run = useRef<{ stream: Generator<GplvmState>; states: GplvmState[] } | null>(null)
  run.current ??= fresh()
  const [states, setStates] = useState<GplvmState[]>(() => run.current?.states ?? [])
  const [fitting, setFitting] = useState(false)
  const token = useRef(0)
  // Unmounting stops a fit in progress.
  useEffect(
    () => () => {
      token.current++
    },
    [],
  )
  const steps = states.length - 1
  const stopped = states[steps]?.status
  const playback = usePlayback(Math.max(1, states.length), { fps: 60 })
  const { seek } = playback
  const fit = () => {
    const id = ++token.current
    const current = run.current
    if (!current) return
    const target = current.states.length - 1 + FIT_STEPS
    setFitting(true)
    const frame = () => {
      if (token.current !== id) return
      const start = performance.now()
      let done = false
      while (performance.now() - start < FRAME_BUDGET_MS) {
        const next = current.stream.next()
        if (next.done) {
          done = true
          break
        }
        current.states.push(next.value)
        if (next.value.status !== undefined || current.states.length - 1 >= target) {
          done = true
          break
        }
      }
      const shown = current.states.slice()
      setStates(shown)
      seek(shown.length - 1)
      if (done) setFitting(false)
      else requestAnimationFrame(frame)
    }
    requestAnimationFrame(frame)
  }
  const reset = () => {
    token.current++
    run.current = fresh()
    setStates(run.current.states)
    setFitting(false)
    seek(0)
  }
  const at = Math.min(playback.frame, steps)
  const state = states[at] ?? states[0]
  const model = useMemo(() => gplvmModel(problem, state.x), [problem, state])
  const latent = useMemo(() => {
    const z = model.latent
    return { x: Array.from({ length: n }, (_, i) => z[2 * i]), y: Array.from({ length: n }, (_, i) => z[2 * i + 1]) }
  }, [model, n])
  const latentPoints = useMemo(() => latent.x.map((x, i) => [x, latent.y[i]] as Vec2), [latent])

  // ── Latent box: held, growing to hold every step seen (a new dataset or kernel refits it) ──
  const extent = Math.max(...latent.x.map(Math.abs), ...latent.y.map(Math.abs))
  const need = Math.max(Math.ceil((extent * 1.15) / 0.5) * 0.5, 2)
  const [held, setHeld] = useState(need)
  // Grown during render (React's pattern for state derived from earlier renders); a new problem remounts the body.
  if (need > held) setHeld(need)
  const half = Math.max(held, need)

  // While fitting, the last background stays: the points and the path move every frame, the raster waits.
  const background = useMemo(() => {
    if (fitting) return null
    const ticks = Array.from({ length: GRID }, (_, k) => -half + (2 * half * (k + 0.5)) / GRID)
    const pts: Vec2[] = []
    for (let i = 0; i < GRID; i++) for (let j = 0; j < GRID; j++) pts.push([ticks[j], ticks[i]])
    const sd = model.sdRatio(pts)
    return { ticks, z: Array.from({ length: GRID }, (_, i) => Array.from(sd.subarray(i * GRID, (i + 1) * GRID))) }
  }, [model, half, fitting])
  const [kept, setKept] = useState(background)
  if (background && background !== kept) setKept(background)
  const shade = background ?? kept

  // ── The reader's latent point: pinned to a font until dragged ──
  const start = Math.max(0, names.indexOf('Libre Baskerville Regular'))
  const [pin, setPin] = useState<Pin>({ font: start })
  const place = (p: Pin): Vec2 => ('font' in p ? latentPoints[p.font] : p.at)
  const point = place(pin)

  // ── The path mode: two pinned ends and the fonts the map draws at evenly spaced points on the segment between them ──
  const pathMode = mode === 'path'
  // The path starts at the reader's point font and ends, by default, at the font farthest from it in the PCA scores.
  const [ends, setEnds] = useState<[Pin, Pin]>(() => {
    const [sx, sy] = latentPoints[start]
    let far = start
    latentPoints.forEach(([x, y], i) => {
      const [fx, fy] = latentPoints[far]
      if ((x - sx) ** 2 + (y - sy) ** 2 > (fx - sx) ** 2 + (fy - sy) ** 2) far = i
    })
    return [{ font: start }, { font: far }]
  })
  const a = place(ends[0])
  const b = place(ends[1])
  const path = useMemo(() => {
    if (!pathMode) return null
    const at: Vec2[] = Array.from({ length: count }, (_, k) => {
      const s = k / (count - 1)
      return [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])]
    })
    const rows = model.project(at)
    const sd = model.sdRatio(at)
    return at.map(([x, y], k) => ({ t: k / (count - 1), x, y, row: rows[k], sd: sd[k] }))
  }, [pathMode, count, model, a[0], a[1], b[0], b[1]]) // eslint-disable-line react-hooks/exhaustive-deps
  const nearestFont = ([x, y]: Vec2) =>
    latentPoints.reduce(
      (best, [xi, yi], i) =>
        (xi - x) ** 2 + (yi - y) ** 2 < (latentPoints[best][0] - x) ** 2 + (latentPoints[best][1] - y) ** 2 ? i : best,
      0,
    )
  const projected = useMemo(() => model.project([point])[0], [model, point[0], point[1]]) // eslint-disable-line react-hooks/exhaustive-deps
  const sdHere = useMemo(() => model.sdRatio([point])[0], [model, point[0], point[1]]) // eslint-disable-line react-hooks/exhaustive-deps
  const nearest = useMemo(
    () =>
      latentPoints
        .map(([x, y], i) => ({ i, d: Math.hypot(x - point[0], y - point[1]) }))
        .sort((p, q) => p.d - q.d)
        .slice(0, 3),
    [latentPoints, point[0], point[1]], // eslint-disable-line react-hooks/exhaustive-deps
  )

  // ── Hover: the font under the pointer ──
  const [hover, setHover] = useState<number | null>(null)

  const classOf = useMemo(() => Array.from(toFlat(ds.y), (c) => String(c)), [ds])
  const italic = useMemo(() => info.flatMap((f, i) => (f.italic ? [i] : [])), [info])

  // Relative to PCA (step 0): the absolute value is about −10⁵, whose ticks all round to the same label.
  const gain = useMemo(
    () => ({ x: states.map((_, k) => k), y: states.map((s) => s.logPosterior - states[0].logPosterior) }),
    [states],
  )

  const flat = useMemo(() => Float64Array.from(toFlat(ds.x)), [ds])
  const rowOf = (i: number) => flat.subarray(i * problem.d, (i + 1) * problem.d)
  const clamp = inBox([-half, half], [-half, half])

  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(shade
            ? [
                heatmap(shade.z, {
                  x: [shade.ticks[0], shade.ticks[GRID - 1]],
                  y: [shade.ticks[0], shade.ticks[GRID - 1]],
                  smooth: 'cells',
                  ramp: 'blues',
                  range: [0, 1],
                  opacity: 0.7,
                  name: 'predictive sd / σ_f',
                }),
              ]
            : []),
          points([
            {
              name: 'font (by design class)',
              x: latent.x,
              y: latent.y,
              groups: classOf,
              groupNames: CLASS_NAMES,
              shapes: true,
            },
            {
              name: 'italic',
              x: italic.map((i) => latent.x[i]),
              y: italic.map((i) => latent.y[i]),
              colour: t.fg,
              symbol: 'emptyCircle',
              size: 15,
              outline: false,
            },
          ]),
          ...(path
            ? [
                lines([{ name: '__path', x: [a[0], b[0]], y: [a[1], b[1]], colour: t.fg, dash: 'dashed' }]),
                points([
                  {
                    name: 'fonts along the path',
                    x: path.map((p) => p.x),
                    y: path.map((p) => p.y),
                    colour: t.fg,
                    size: 7,
                  },
                ]),
              ]
            : []),
          ...(hover !== null
            ? [
                points([
                  {
                    name: '__hovered',
                    x: [latent.x[hover]],
                    y: [latent.y[hover]],
                    colour: t.fg,
                    symbol: 'emptyCircle',
                    size: 20,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'latent x₁', limits: [-half, half] },
          y: { label: 'latent x₂', limits: [-half, half] },
        },
      ),
    [t, shade, latent, classOf, italic, path, a[0], a[1], b[0], b[1], hover, half], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'log posterior gain', x: gain.x, y: gain.y, colour: slot(t, 0) }]),
          points([{ name: 'shown step', x: [at], y: [gain.y[at] ?? 0], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'L-BFGS step', limits: [0, Math.max(FIT_STEPS, Math.ceil(steps / FIT_STEPS) * FIT_STEPS)] },
          y: { label: 'log posterior − PCA’s', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [t, gain, at, steps],
  )

  const readouts = [
    ...(steps > 0
      ? [{ label: 'step', value: `${at} of ${steps}${stopped && stopped !== 'completed' ? ' (converged)' : ''}` }]
      : []),
    // The gain over PCA, as the chart draws it: the absolute log posterior is about −10⁵ and reads as noise.
    { label: 'log posterior − PCA’s', value: f3(gain.y[at] ?? 0) },
    { label: 'lengthscale ℓ', value: f3(model.lengthScale) },
    { label: 'noise σ² / σ_f²', value: f3(model.noiseVariance / model.signalVariance) },
    ...(path
      ? [
          { label: 'path', value: `(${f3(a[0])}, ${f3(a[1])}) → (${f3(b[0])}, ${f3(b[1])})` },
          { label: 'largest predictive sd / σ_f on it', value: f3(Math.max(...path.map((p) => p.sd))) },
        ]
      : [
          { label: 'latent point', value: `(${f3(point[0])}, ${f3(point[1])})` },
          { label: 'predictive sd / σ_f there', value: f3(sdHere) },
        ]),
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A GPLVM manifold of fonts"
      purpose="A two-dimensional GPLVM maps every latent point to a whole font: dragging a point through the latent space draws fonts between the real ones, and the predictive sd shows where the map is guessing."
      playback={playback}
      readouts={readouts}
      controls={
        <div className="flex w-full flex-col gap-3">
          {controls}
          <ControlPanel title="3 · fit (MAP, L-BFGS from PCA)">
            <div className="flex items-end gap-2">
              <button
                type="button"
                className={BUTTON}
                aria-label="Fit"
                onClick={fit}
                disabled={fitting || stopped !== undefined}
              >
                <Play className="size-3.5" />
                {fitting ? 'fitting…' : steps === 0 ? `fit ${FIT_STEPS} steps` : `${FIT_STEPS} more steps`}
              </button>
              <button type="button" className={BUTTON} onClick={reset} disabled={fitting || steps === 0}>
                <RotateCcw className="size-3.5" />
                back to PCA
              </button>
            </div>
            {steps > 0 && <Player controller={playback} stamp={(p) => (p === 0 ? 'PCA' : `step ${p}`)} />}
          </ControlPanel>
        </div>
      }
      caption={`${n} fonts (Google Fonts, OFL and Apache 2.0; omai-engine’s fonts dataset), each the vector of ${problem.d.toLocaleString()} numbers that outline "${word}" in dense correspondence (the outlines carry no advance widths, so the letters are set a fixed gap apart). Press "fit" to run L-BFGS on the GPLVM's log posterior from the PCA scores (the GPLVM composed from omai-engine's kernels, Cholesky factor, autodiff and lbfgsAlgorithm); the curve (the log posterior's gain over PCA) grows as it runs and the player scrubs back through the steps. Left: the latent space, fonts coloured and shaped by design class, italics ringed, over the predictive sd of the map as a fraction of σ_f (0 at the fonts, 1 far from them). Drag the round handle, or press anywhere, to move the latent point: the large word is the GPLVM's mean font there, and below it are the three nearest real fonts. With "show: path", drag the start and end handles instead: the strip below sets the GPLVM's mean font at evenly spaced points on the segment between them, each with its predictive sd, so the morph is smooth where the path stays near real fonts and drifts towards the mean font where it crosses empty space. Hover a font to see its name and outline.`}
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-[1.1fr_1fr]">
          <ResponsiveChart
            aspect={1}
            build={buildLatent}
            overlay={
              <>
                <NearestHover points={latentPoints} onHover={(i) => setHover(i < 0 ? null : i)} />
                {path ? (
                  <DraggablePoints
                    points={[a, b]}
                    labels={['start', 'end']}
                    constrain={clamp}
                    colour={t.fg}
                    onChange={(ps) => setEnds([{ at: ps[0] as Vec2 }, { at: ps[1] as Vec2 }])}
                  />
                ) : (
                  <DraggablePoints
                    points={[point]}
                    labels={['font']}
                    place
                    constrain={clamp}
                    colour={t.fg}
                    onChange={(ps) => ps[0] && setPin({ at: ps[0] as Vec2 })}
                  />
                )}
              </>
            }
          />
          <div className="flex flex-col justify-between gap-3 overflow-hidden">
            {path ? (
              // The path's two ends, large, each beside the real font nearest to it.
              ([0, count - 1] as const).map((k) => (
                <GlyphWord
                  key={k}
                  row={path[k].row}
                  layout={layout}
                  label={`${k === 0 ? 'start' : 'end'} at (${f3(path[k].x)}, ${f3(path[k].y)}) · nearest real font ${names[nearestFont([path[k].x, path[k].y])]}`}
                  strong
                />
              ))
            ) : (
              <>
                <GlyphWord
                  row={projected}
                  layout={layout}
                  label={`GPLVM mean at (${f3(point[0])}, ${f3(point[1])})`}
                  strong
                />
                <div className="grid grid-cols-3 gap-3">
                  {nearest.map(({ i }) => (
                    <GlyphWord key={i} row={rowOf(i)} layout={layout} label={names[i]} />
                  ))}
                </div>
              </>
            )}
            <div className="min-h-20 rounded-md border border-dashed p-2">
              {hover !== null ? (
                <GlyphWord
                  row={rowOf(hover)}
                  layout={layout}
                  label={`${names[hover]} · ${info[hover].cls}${info[hover].italic ? ' · italic' : ''}`}
                />
              ) : (
                <div className="text-xs text-muted-foreground">Hover a font in the latent space to see it here.</div>
              )}
            </div>
          </div>
        </div>
        {path && (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] content-start gap-3">
            {path.map((p, k) => (
              <GlyphWord
                key={k}
                row={p.row}
                layout={layout}
                label={`${k === 0 ? 'start' : k === count - 1 ? 'end' : `t = ${f3(p.t)}`} · sd ${f3(p.sd)}`}
                strong
                large={false}
              />
            ))}
          </div>
        )}
        {steps > 0 ? (
          <ResponsiveChart aspect={720 / 200} narrowAspect={1.8} build={buildGain} />
        ) : (
          // Before a fit there is no path, only PCA's point: say what will be drawn here instead of an empty frame.
          <div className="flex h-40 items-center justify-center rounded-md border border-dashed p-4 text-center text-sm text-muted-foreground">
            Press “fit” to run L-BFGS from the PCA scores: the gain in log posterior over PCA is drawn here, step by
            step.
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
