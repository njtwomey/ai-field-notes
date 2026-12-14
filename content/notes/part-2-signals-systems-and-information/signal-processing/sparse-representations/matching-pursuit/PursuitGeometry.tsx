import { useCallback, useMemo } from 'react'
import { cartesian, type FieldArrow, type Layer, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pursuitSteps, type PursuitStep } from './pursuitSteps'

type Vec = [number, number]
const R = 2.2
const MAX_STEPS = 30
const FLOOR = 1e-12

const SUB = ['₁', '₂', '₃', '₄']

type DictionaryId = 'spread' | 'coherent' | 'four'
type Method = 'mp' | 'omp'

/** Atom directions in degrees: three or four spread out, or a basis of two atoms 25° apart. */
const DICTIONARIES: Record<DictionaryId, number[]> = {
  spread: [0, 70, 125],
  coherent: [0, 25],
  four: [0, 45, 100, 150],
}
const DICTIONARY_OPTIONS: { value: DictionaryId; label: string }[] = [
  { value: 'spread', label: 'three spread atoms' },
  { value: 'coherent', label: 'two atoms 25° apart' },
  { value: 'four', label: 'four atoms' },
]
const METHOD_OPTIONS: { value: Method; label: string }[] = [
  { value: 'mp', label: 'matching pursuit' },
  { value: 'omp', label: 'orthogonal matching pursuit' },
]

/** The signal y stays in [−2, 2]² on a grid of 0.05, as its two coordinates did. */
const KEEP_Y = chain(onGrid(0.05), inBox([-2, 2], [-2, 2]))
const atomName = (j: number) => `$d_${j + 1}$`
/** The same name as plain text, for a readout value (values are not set as TeX). */
const atomText = (j: number) => `d${SUB[j]}`

/** An arrow with a label at its tip. */
type Arrow = { from: Vec; to: Vec; label?: string }

/** Arrows of one colour as a layer, and their tip labels as another; no layers for no arrows. */
function arrowLayers(arrows: readonly Arrow[], colour: string, width: number, head: number): Layer[] {
  if (arrows.length === 0) return []
  const field: FieldArrow[] = arrows.map((a) => ({ from: a.from, to: a.to, magnitude: 1 }))
  const labelled = arrows.filter((a) => a.label !== undefined)
  return [
    vectorField(field, { colour, width, head }),
    ...(labelled.length
      ? [
          points([
            {
              x: labelled.map((a) => a.to[0]),
              y: labelled.map((a) => a.to[1]),
              labels: labelled.map((a) => a.label ?? ''),
              symbol: 'none',
              labelOffset: [4, -8],
              labelColour: colour,
            },
          ]),
        ]
      : []),
  ]
}

/** Matching pursuit and orthogonal matching pursuit in the plane, with an overcomplete dictionary of unit atoms. */
export function PursuitGeometry() {
  const tk = useTokens()
  const { values, set } = useParams({
    dictionary: 'spread' as DictionaryId,
    method: 'mp' as Method,
    yx: 1.3,
    yy: 1.1,
  })
  const { dictionary, method, yx, yy } = values

  const atoms = useMemo(
    () => DICTIONARIES[dictionary].map((a): Vec => [Math.cos((a * Math.PI) / 180), Math.sin((a * Math.PI) / 180)]),
    [dictionary],
  )
  const y: Vec = useMemo(() => [yx, yy], [yx, yy])

  const runs = useMemo(() => {
    const D = [atoms.map((d) => d[0]), atoms.map((d) => d[1])]
    const mp = pursuitSteps('mp', D, y, MAX_STEPS)
    const omp = pursuitSteps('omp', D, y, MAX_STEPS)
    return { mp, omp }
  }, [atoms, y])

  const states = method === 'mp' ? runs.mp : runs.omp
  const count = Math.max(runs.mp.length, runs.omp.length, 3)
  const playback = usePlayback(count, { fps: 60 })
  const t = Math.min(playback.frame, count - 1)
  const at = (list: PursuitStep[]) => list[Math.min(t, list.length - 1)]
  const current = at(states)

  const layers = useMemo(() => {
    const spans: { x: number[]; y: number[] } = { x: [], y: [] }
    for (const d of atoms) {
      spans.x.push(-3 * d[0], 3 * d[0], 3 * d[0])
      spans.y.push(-3 * d[1], 3 * d[1], NaN)
    }
    const dictionaryArrows: Arrow[] = atoms.map((d, j) => ({ from: [0, 0], to: d, label: atomName(j) }))
    const path: Arrow[] = []
    if (method === 'mp') {
      // Each matching pursuit step adds a multiple of one atom: the approximation walks parallel to the atoms.
      let a: Vec = [0, 0]
      for (let i = 1; i <= Math.min(t, states.length - 1); i++) {
        const x = states[i].x
        const next: Vec = [0, 0]
        x.forEach((c, j) => {
          next[0] += c * atoms[j][0]
          next[1] += c * atoms[j][1]
        })
        path.push({ from: a, to: next })
        a = next
      }
    } else {
      // Orthogonal matching pursuit refits every chosen coefficient: draw x_j d_j tip to tail in the order picked.
      const x = current.x
      let a: Vec = [0, 0]
      for (const j of current.support) {
        const next: Vec = [a[0] + x[j] * atoms[j][0], a[1] + x[j] * atoms[j][1]]
        path.push({ from: a, to: next, label: `${formatNumber(x[j])} ${atomName(j)}` })
        a = next
      }
    }
    const r = current.residual
    const approx: Vec = [y[0] - r[0], y[1] - r[1]]
    return { spans, dictionary: dictionaryArrows, path, approx }
  }, [atoms, current, method, states, t, y])

  const decay = useMemo(() => {
    const line = (list: PursuitStep[]) => ({
      x: list.map((s) => s.t),
      y: list.map((s) => Math.max(s.residualNorm, FLOOR)),
    })
    return { mp: line(runs.mp), omp: line(runs.omp) }
  }, [runs])
  const mpNow = at(runs.mp)
  const ompNow = at(runs.omp)

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'atom spans', x: layers.spans.x, y: layers.spans.y, colour: tk.muted, width: 1 }]),
          ...arrowLayers(layers.dictionary, tk.muted, 1, 7),
          ...arrowLayers(layers.path, method === 'mp' ? tk.tab0 : tk.tab1, 1.5, 7),
          lines([
            {
              name: 'residual $r$',
              x: [layers.approx[0], y[0]],
              y: [layers.approx[1], y[1]],
              colour: tk.tab2,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'signal $y$', x: [y[0]], y: [y[1]], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          aspect: 'equal',
          x: { label: 'first coordinate', limits: [-R, R] },
          y: { label: 'second coordinate', limits: [-R, R] },
        },
      ),
    [layers, method, y, tk],
  )
  const buildDecay = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'matching pursuit', x: decay.mp.x, y: decay.mp.y, colour: tk.tab0, markers: true },
            { name: 'orthogonal matching pursuit', x: decay.omp.x, y: decay.omp.y, colour: tk.tab1, markers: true },
          ]),
          points([
            {
              name: 'step $t$',
              x: [mpNow.t, ompNow.t],
              y: [Math.max(mpNow.residualNorm, FLOOR), Math.max(ompNow.residualNorm, FLOOR)],
              colour: tk.fg,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step $t$', limits: [0, count - 1] },
          y: { label: 'residual norm $\\|r\\|$', scale: 'log', limits: [FLOOR, 10] },
        },
      ),
    [decay, mpNow, ompNow, count, tk],
  )

  const picked = current.support.map(atomText).join(', ') || 'none'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pursuit in the plane: one atom per step"
      caption="Left: the atoms $d_1, d_2, \ldots$ are unit arrows and their spans are faint lines. Drag the signal $y$. The coloured arrows build the approximation $Dx$, and the dashed line is the residual $r = y - Dx$. Matching pursuit adds a multiple of one atom per step, so its path runs parallel to the atoms and zigzags between two of them, closing the gap by a constant factor each time. Orthogonal matching pursuit refits both chosen coefficients at step 2 and lands on $y$ exactly. Right: the residual norm of both pursuits on a log scale. With the dictionary of two atoms $25^\circ$ apart, each matching pursuit step shrinks the residual by the factor $\cos 25^\circ \approx 0.91$, so the zigzag is slow."
      playback={playback}
      controls={
        <>
          <Select
            width="auto"
            label="dictionary"
            value={dictionary}
            onChange={(v) => set({ dictionary: v })}
            options={DICTIONARY_OPTIONS}
          />
          <Select
            width="auto"
            label="pursuit drawn"
            value={method}
            onChange={(v) => set({ method: v })}
            options={METHOD_OPTIONS}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'atoms picked', value: picked },
        { label: '$\\|r\\|$, matching pursuit', value: formatNumber(mpNow.residualNorm) },
        { label: '$\\|r\\|$, orthogonal matching pursuit', value: formatNumber(ompNow.residualNorm) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[y]}
              labels={['y']}
              colour={tk.tab3}
              constrain={KEEP_Y}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ yx: p[0], yy: p[1] })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildDecay} />
      </div>
    </FigureFrame>
  )
}
