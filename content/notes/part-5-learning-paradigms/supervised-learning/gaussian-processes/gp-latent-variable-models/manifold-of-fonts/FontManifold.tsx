import { useEffect, useMemo, useRef, useState } from 'react'
import palette from '@design/palette.json'
import { Button } from '@/components/ui/button'
import { cartesian, heatmap, lines, points, type Polygon, polygons, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Tex,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { FONT_CLASSES, type FontInfo } from 'omai-engine/datasets/outlines'
import { glyphContoursOf, loadFontTable, type FontGlyph, type FontTable } from '../_shared/fontTable'
import {
  centre,
  gplvmFitter,
  pcaScores,
  predictor,
  type GplvmState,
  type Point,
  type Predictor,
} from '../_shared/gplvm'
import { linspace, toFlat } from 'omai-engine/tensor'

const LIM = 3
const GRID = 41
const AXIS = toFlat(linspace(-LIM, LIM, GRID))
const ITERATIONS = 300
/** Words in the interpolation strip, and their spacing in font units. */
const STRIP = 6
const STRIP_COL = 4400
const STRIP_ROW = 1000
/** Fixed ranges of the glyph plots, in font units. */
const WORD_X: [number, number] = [-80, 4200]
const WORD_Y: [number, number] = [-60, 800]
const REST_Y: [number, number] = [-260, 780]
const STRIP_X: [number, number] = [-100, 3 * STRIP_COL - 300]
const STRIP_Y: [number, number] = [-STRIP_ROW - 120, 800]
/** Milliseconds of fitting per animation frame, so the page stays responsive while the model learns. */
const FRAME_BUDGET = 12
/** Rounds a latent coordinate to the slider step of 0.01 and keeps it in the plotted square. */
const snapLatent = (v: number) => Math.min(LIM, Math.max(-LIM, Math.round(v * 100) / 100))

const CLASSES = FONT_CLASSES

type Subset = 'all' | 'upright' | 'proportional'
const SUBSETS: { value: Subset; label: string }[] = [
  { value: 'all', label: 'all fonts' },
  { value: 'upright', label: 'no italics' },
  { value: 'proportional', label: 'no monospace' },
]
const inSubset = (f: FontInfo, s: Subset) =>
  s === 'upright' ? !f.italic : s === 'proportional' ? f.cls !== 'mono' : true

type Pair = 'weight' | 'style' | 'mono'
const PAIRS: { value: Pair; label: string }[] = [
  { value: 'weight', label: 'weight' },
  { value: 'style', label: 'sans–didone' },
  { value: 'mono', label: 'mono–italic' },
]

const fontName = (f: FontInfo) => `${f.family} ${f.style}`

type FontData = FontTable
type Vec2 = [number, number]

/** The font table, or the error that stopped it loading. */
function useFonts(): { data?: FontData; error?: Error } {
  const [result, setResult] = useState<{ data?: FontData; error?: Error }>({})
  useEffect(() => {
    let live = true
    loadFontTable().then(
      (data) => live && setResult({ data }),
      (error: unknown) => live && setResult({ error: error instanceof Error ? error : new Error(String(error)) }),
    )
    return () => {
      live = false
    }
  }, [])
  return result
}

/** The fitted manifold on one subset of fonts: latent points, the GP posterior and its standard deviation grid. */
type Model = {
  idx: number[]
  state: GplvmState
  p: Predictor
  mean: number[]
  scale: number
  sdGrid: number[][]
  /** Output vector (in font units) generated at latent point x. */
  generate: (x: Point) => number[]
}

type FitProgress = { subset: Subset; idx: number[]; X: Point[]; iteration: number; ms: number; model?: Model }

/**
 * Fits a 2-D GP-LVM to the chosen fonts in the browser, a few Adam steps per animation frame, and reports progress so
 * that the latent points can be drawn moving into place.
 */
function useManifoldFit(
  data: FontData | undefined,
  subset: Subset,
  onFitted: (model: Model) => void,
): FitProgress | undefined {
  const [progress, setProgress] = useState<FitProgress>()
  const fitted = useRef(onFitted)
  useEffect(() => {
    fitted.current = onFitted
  })
  useEffect(() => {
    if (!data) return
    const idx = data.fonts.flatMap((f, i) => (inSubset(f, subset) ? [i] : []))
    let ms = 0
    let frame = 0
    let t = performance.now()
    const { Y: centred, mean } = centre(idx.map((i) => data.vectors[i]))
    // One scale for every coordinate, so that the kernel variance is near 1 and distances keep their meaning.
    const scale = Math.sqrt(
      centred.reduce((s, r) => s + r.reduce((a, v) => a + v * v, 0), 0) / (idx.length * mean.length),
    )
    const Y = centred.map((r) => r.map((v) => v / scale))
    const fitter = gplvmFitter(Y, pcaScores(Y))
    ms += performance.now() - t
    let state = fitter.run(0)
    const tick = () => {
      t = performance.now()
      do state = fitter.run(5)
      while (fitter.iteration < ITERATIONS && performance.now() - t < FRAME_BUDGET)
      ms += performance.now() - t
      if (fitter.iteration < ITERATIONS) {
        setProgress({ subset, idx, X: state.X, iteration: fitter.iteration, ms })
        frame = requestAnimationFrame(tick)
        return
      }
      t = performance.now()
      const p = predictor(Y, state)
      const sdGrid = AXIS.map((b) => AXIS.map((a) => p.sd([a, b]) / state.sf))
      const generate = (x: Point) => p.mean(x).map((v, d) => mean[d] + scale * v)
      ms += performance.now() - t
      const model = { idx, state, p, mean, scale, sdGrid, generate }
      setProgress({ subset, idx, X: state.X, iteration: fitter.iteration, ms, model })
      fitted.current(model)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [data, subset])
  return progress?.subset === subset ? progress : undefined
}

/** Contours of one glyph from a font vector, shifted right by dx and up by dy. */
function placedContours(v: number[], g: FontGlyph, dx: number, dy = 0): Vec2[][] {
  return glyphContoursOf(v, g).map((c) => c.x.map((x, i): Vec2 => [x + dx, c.y[i] + dy]))
}

/** A line of text set from a font vector: glyph contours placed by the vector's own advance widths, glyph by glyph. */
function setLine(v: number[], glyphs: Map<string, FontGlyph>, text: string, dy = 0) {
  const letters: Vec2[][][] = []
  const starts: number[] = []
  let x = 0
  for (const ch of text) {
    const g = glyphs.get(ch)!
    starts.push(x)
    letters.push(placedContours(v, g, x, dy))
    x += v[g.advance]
  }
  return { letters, starts, width: x }
}

/** Twice the signed area of a closed contour (positive anticlockwise). */
const signedArea = (c: readonly Vec2[]) =>
  c.reduce((s, p, i) => {
    const q = c[(i + 1) % c.length]
    return s + p[0] * q[1] - q[0] * p[1]
  }, 0)

/**
 * One glyph as a single filled polygon: the outer contour, then each counter joined to it by a cut that is drawn there
 * and back, with the counter wound against the outer contour, so the counters stay open under any fill rule.
 */
function glyphPolygon(contours: readonly Vec2[][], colour: string): Polygon {
  const [outer, ...counters] = contours
  const turn = Math.sign(signedArea(outer))
  const ring: Vec2[] = [...outer, outer[0]]
  for (const c of counters) {
    const hole = Math.sign(signedArea(c)) === turn ? [...c].reverse() : c
    ring.push(...hole, hole[0], outer[0])
  }
  return { points: ring, colour, opacity: 1, edges: false }
}

/**
 * Options of a glyph panel: no axes, equal units, the given ranges. Hidden axes keep the figure's axis padding, so the
 * padding goes too (a wide word panel is shorter than that padding and would have no plot left).
 */
const bare = (fig: Figure, x: [number, number], y: [number, number]) => ({
  figure: { ...fig, padding: { top: 0, right: 0, bottom: 0, left: 0 } },
  aspect: 'equal' as const,
  legend: false,
  x: { limits: x, show: false, splitLine: false },
  y: { limits: y, show: false, splitLine: false },
})

/** The colour of design class k: palette slots in class order. */
const classColour = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5][k] ?? t.fg

/** Latent point of the first font in `idx` that matches, in order of preference. */
function pick(fonts: readonly FontInfo[], idx: number[], tests: ((f: FontInfo) => boolean)[]): number {
  for (const test of tests) {
    const i = idx.find((j) => test(fonts[j]))
    if (i !== undefined) return i
  }
  return idx[0]
}

function pairEnds(fonts: readonly FontInfo[], idx: number[], pair: Pair): [number, number] {
  const is = (family: string, style: string) => (f: FontInfo) => f.family === family && f.style === style
  if (pair === 'weight') {
    const weights = idx.map((i) => fonts[i].weight)
    const [lo, hi] = [Math.min(...weights), Math.max(...weights)]
    return [
      pick(fonts, idx, [is('Source Sans 3', 'Light'), (f) => f.weight === lo]),
      pick(fonts, idx, [is('Source Sans 3', 'Black'), (f) => f.weight === hi]),
    ]
  }
  if (pair === 'style')
    return [
      pick(fonts, idx, [is('Roboto', 'Light'), (f) => f.cls === 'sans']),
      pick(fonts, idx, [is('Bodoni Moda', 'Black'), (f) => f.cls === 'didone']),
    ]
  return [
    pick(fonts, idx, [is('Courier Prime', 'Regular'), (f) => f.cls === 'mono', (f) => f.cls === 'slab']),
    pick(fonts, idx, [is('Libre Baskerville', 'Italic'), (f) => f.italic, (f) => f.cls === 'didone']),
  ]
}

/**
 * Moves the latent point so that the P's foot-serif tip goes to the target while the left edge of the P's stem stays
 * where it is: gradient descent on the summed squared distances, from the current point. This is Campbell and Kautz's
 * editing rule in miniature. The dragged vertices pull on the latent point, and every vertex of every glyph follows the
 * manifold.
 */
function project(m: Model, dims: { tip: number; stem: number }, start: Point, target: Vec2): Point {
  const now = m.generate(start)
  const goals: [number, number][] = [
    [dims.tip, target[0]],
    [dims.tip + 1, target[1]],
    [dims.stem, now[dims.stem]],
    [dims.stem + 1, now[dims.stem + 1]],
  ]
  const at = (x: Point) =>
    m.p
      .meanAt(
        x,
        goals.map(([d]) => d),
      )
      .map((v, k) => m.mean[goals[k][0]] + m.scale * v)
  const cost = (x: Point) => at(x).reduce((s, v, k) => s + (v - goals[k][1]) ** 2, 0)
  let x: Point = [...start]
  let c = cost(x)
  let eta = 1e-4
  for (let it = 0; it < 40; it++) {
    const g = at(x)
    const grad: Point = [0, 0]
    goals.forEach(([d, v], k) => {
      const gd = m.p.meanGrad(x, d)
      grad[0] += 2 * m.scale * (g[k] - v) * gd[0]
      grad[1] += 2 * m.scale * (g[k] - v) * gd[1]
    })
    let accepted = false
    while (eta > 1e-12) {
      const cand: Point = [
        Math.min(Math.max(x[0] - eta * grad[0], -LIM), LIM),
        Math.min(Math.max(x[1] - eta * grad[1], -LIM), LIM),
      ]
      const cc = cost(cand)
      if (cc < c) {
        x = cand
        c = cc
        eta *= 1.5
        accepted = true
        break
      }
      eta /= 2
    }
    if (!accepted) break
  }
  return x
}

/** A manifold of real fonts, learned in the browser: drag the latent point, or drag the foot serif of the "P". */
export function FontManifold() {
  const tk = useTokens()
  const { data, error } = useFonts()
  const { values: state, set } = useParams({ x1: 0, x2: 0, subset: 'all' as Subset, pair: 'style' as Pair })
  const { subset, pair } = state
  const { x1: latent1, x2: latent2 } = state
  const here: Point = [latent1, latent2]
  const setLatent = (p: readonly number[]) => set({ x1: snapLatent(p[0]), x2: snapLatent(p[1]) })
  // The font the latent point is nearest: after a refit, the point moves to where that font now sits.
  const follow = useRef<string>('Libre Baskerville Regular')
  const fit = useManifoldFit(data, subset, (m) => {
    if (!data) return
    const k = m.idx.findIndex((i) => fontName(data.fonts[i]) === follow.current)
    const at = m.state.X[k < 0 ? 0 : k]
    set({ x1: at[0], x2: at[1] })
  })

  const glyphs = useMemo(() => new Map((data?.glyphs ?? []).map((g) => [g.char, g])), [data])
  const others = useMemo(
    () => (data ? data.glyphs.map((g) => g.char).filter((c) => !data.display.includes(c)) : []).join(''),
    [data],
  )
  const model = fit?.model

  // The nearest training font to the latent point: shown while the model is still fitting, and named in the readout.
  const nearest = useMemo(() => {
    if (!fit) return undefined
    let best = { i: fit.idx[0], d: Infinity }
    fit.X.forEach((p, k) => {
      const d = Math.hypot(p[0] - latent1, p[1] - latent2)
      if (d < best.d) best = { i: fit.idx[k], d }
    })
    return best
  }, [fit, latent1, latent2])
  useEffect(() => {
    if (data && nearest && fit?.model) follow.current = fontName(data.fonts[nearest.i])
  }, [data, nearest, fit])

  const vector = useMemo(() => {
    if (model) return model.generate([latent1, latent2])
    return data && nearest ? data.vectors[nearest.i] : undefined
  }, [model, data, nearest, latent1, latent2])

  const word = useMemo(
    () => (vector && data ? setLine(vector, glyphs, data.display) : undefined),
    [vector, data, glyphs],
  )
  const rest = useMemo(() => (vector ? setLine(vector, glyphs, others, 0) : undefined), [vector, glyphs, others])

  const ends = useMemo(() => (data && fit ? pairEnds(data.fonts, fit.idx, pair) : undefined), [data, fit, pair])
  const strip = useMemo(() => {
    if (!model || !ends || !data) return undefined
    const a = model.state.X[model.idx.indexOf(ends[0])]
    const b = model.state.X[model.idx.indexOf(ends[1])]
    const letters: Vec2[][][] = []
    const path: Point[] = []
    for (let s = 0; s < STRIP; s++) {
      const u = s / (STRIP - 1)
      const x: Point = [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]
      path.push(x)
      // Three words to a row, read left to right and then down.
      const line = setLine(model.generate(x), glyphs, data.display, -Math.floor(s / 3) * STRIP_ROW)
      letters.push(...line.letters.map((g) => g.map((c) => c.map(([px, py]): Vec2 => [px + (s % 3) * STRIP_COL, py]))))
    }
    return { letters, path }
  }, [model, ends, data, glyphs])

  const raster = useMemo(
    () =>
      heatmap(model?.sdGrid ?? FLAT, {
        x: AXIS,
        y: AXIS,
        ramp: palette.sequential,
        range: [0, 1],
        label: 'sd ÷ $\\sigma_f$',
      }),
    [model],
  )

  if (error) return <p className="text-sm text-destructive">{error.message}</p>
  if (!data || !fit || !word || !rest || !nearest) {
    return (
      <FigureFrame
        width="fill"
        height="auto"
        exportFormats={[]}
        title="A manifold of real fonts, learned in your browser"
      >
        <p className="text-sm text-muted-foreground">Loading the fonts…</p>
      </FigureFrame>
    )
  }

  const P = glyphs.get('P')!
  const pAt = data.display.indexOf('P')
  const dims = { tip: P.offset + 2 * data.handle, stem: P.offset + 2 * data.anchor }
  const pShift = word.starts[pAt]
  const tip: Vec2 = [vector![dims.tip] + pShift, vector![dims.tip + 1]]

  const classOf = fit.idx.map((i) => CLASSES.indexOf(data.fonts[i].cls))
  const buildLatent = (fig: Figure) => {
    const sets: PointSet[] = CLASSES.flatMap((cls, k) => {
      const at = fit.X.filter((_, n) => classOf[n] === k)
      return at.length === 0
        ? []
        : [{ name: cls, x: at.map((p) => p[0]), y: at.map((p) => p[1]), colour: classColour(tk, k) }]
    })
    const route = strip
      ? [
          lines([{ name: 'path', x: strip.path.map((p) => p[0]), y: strip.path.map((p) => p[1]), colour: tk.fg }]),
          points([
            {
              name: 'path',
              x: strip.path.map((p) => p[0]),
              y: strip.path.map((p) => p[1]),
              colour: tk.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ]
      : []
    return cartesian([raster, ...(sets.length > 0 ? [points(sets)] : []), ...route], {
      figure: fig,
      x: { label: '$x_1$', limits: [-LIM, LIM] },
      y: { label: '$x_2$', limits: [-LIM, LIM] },
    })
  }
  const buildWord = (fig: Figure) =>
    cartesian(
      [
        lines([
          { x: WORD_X, y: [0, 0], colour: tk.muted, width: 1 },
          { x: WORD_X, y: [data.capHeight, data.capHeight], colour: tk.muted, width: 1 },
        ]),
        polygons(word.letters.map((g) => glyphPolygon(g, tk.fg))),
      ],
      bare(fig, WORD_X, WORD_Y),
    )
  const restX: [number, number] = [-80, Math.max(rest.width, 1) * 1.02]
  const buildRest = (fig: Figure) =>
    cartesian([polygons(rest.letters.map((g) => glyphPolygon(g, tk.muted)))], bare(fig, restX, REST_Y))
  const buildStrip = (fig: Figure) =>
    cartesian([polygons((strip?.letters ?? []).map((g) => glyphPolygon(g, tk.fg)))], bare(fig, STRIP_X, STRIP_Y))
  const ratio = (x: [number, number], y: [number, number]) => (x[1] - x[0]) / (y[1] - y[0])

  const tourTo = (i: number) => {
    const k = fit.idx.indexOf(i)
    if (k < 0) return
    set({ x1: fit.X[k][0], x2: fit.X[k][1] })
  }
  const tour = [
    ['Roboto', 'Light'],
    ['Libre Baskerville', 'Italic'],
    ['Bodoni Moda', 'Black'],
    ['Courier Prime', 'Regular'],
  ].map(([family, style]) => data.fonts.findIndex((f) => f.family === family && f.style === style))

  const sd = model ? model.p.sd(here) / model.state.sf : undefined
  const D = data.vectors[0].length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A manifold of real fonts, learned in your browser"
      caption={
        <>
          {fit.idx.length} font instances from the Google Fonts repository, each a vector of {D.toLocaleString()}{' '}
          numbers: {data.glyphs.length} capitals in dense correspondence plus their advance widths. The 2-D GP-LVM is
          fitted here, in your browser, starting from PCA; the fit is redone when the set of fonts changes. Left: the
          latent space, with the training fonts by design class and the posterior standard deviation of the mapping as a
          fraction of <Tex>{'\\sigma_f'}</Tex> (dark is uncertain). Drag the purple round handle to generate the font at
          that location. Right: the generated word and the other capitals it was trained on. Drag the orange handle on
          the right foot serif of the “P”: the latent point moves to where the manifold puts the serif tip under the
          pointer while the left edge of the stem stays put, and every other letter changes with it. Below: the word
          generated at six evenly spaced points on the straight line between two training fonts, drawn as the path of
          diamonds on the left.
        </>
      }
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="latent $x_1$"
              value={latent1}
              onChange={(v) => set({ x1: snapLatent(v) })}
              min={-LIM}
              max={LIM}
              step={0.01}
            />
            <NumberField
              label="latent $x_2$"
              value={latent2}
              onChange={(v) => set({ x2: snapLatent(v) })}
              min={-LIM}
              max={LIM}
              step={0.01}
            />
            <Choice label="learn from" value={subset} options={SUBSETS} onChange={(v) => set({ subset: v })} />
            <Choice label="interpolate" value={pair} options={PAIRS} onChange={(v) => set({ pair: v })} />
          </div>
          <div className="flex flex-wrap items-end gap-2">
            {tour.map((i) => (
              <Button
                variant="outline"
                size="sm"
                key={i}
                onClick={() => tourTo(i)}
                disabled={i < 0 || !fit.idx.includes(i)}
              >
                {i >= 0 ? fontName(data.fonts[i]) : '—'}
              </Button>
            ))}
            <Button variant="outline" size="sm" onClick={() => set({ x1: LIM, x2: LIM })}>
              Far from every font
            </Button>
          </div>
        </div>
      }
      readouts={[
        {
          label: 'fit',
          value: model
            ? `${ITERATIONS} steps in ${Math.round(fit.ms)} ms`
            : `fitting… step ${fit.iteration} of ${ITERATIONS}`,
        },
        { label: 'posterior sd ÷ $\\sigma_f$', value: sd === undefined ? '—' : formatNumber(sd) },
        {
          label: 'nearest training font',
          value: `${fontName(data.fonts[nearest.i])} (distance ${formatNumber(nearest.d)})`,
        },
      ]}
    >
      <div className="grid items-center gap-4 md:grid-cols-[6fr_5fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={393 / 330}
          build={buildLatent}
          overlay={
            <DraggablePoints
              points={[here]}
              constrain={inBox([-LIM, LIM], [-LIM, LIM])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setLatent(p)
              }}
              colour={tk.tab6}
              labels={['font']}
            />
          }
        />
        <div className="flex min-w-0 flex-col gap-3" aria-label={`The word ${data.display} in the generated font`}>
          <ResponsiveChart
            aspect={ratio(WORD_X, WORD_Y)}
            build={buildWord}
            overlay={
              model ? (
                <DraggablePoints
                  points={[tip]}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setLatent(project(model, dims, here, [p[0] - pShift, p[1]]))
                  }}
                  colour={tk.tab1}
                  labels={['serif']}
                />
              ) : undefined
            }
          />
          <ResponsiveChart aspect={ratio(restX, REST_Y)} build={buildRest} />
        </div>
      </div>
      {strip && (
        <div className="w-full" aria-label="The word generated along a straight line between two training fonts">
          <ResponsiveChart aspect={ratio(STRIP_X, STRIP_Y)} build={buildStrip} />
        </div>
      )}
    </FigureFrame>
  )
}

const FLAT = AXIS.map(() => AXIS.map(() => 1))
