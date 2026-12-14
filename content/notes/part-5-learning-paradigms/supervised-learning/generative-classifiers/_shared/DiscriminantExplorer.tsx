import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { covOf, discriminantStudy, type V } from './discriminant'

const BOX = 4
const GRID = Array.from(toFlat(linspace(-BOX, BOX, 51)))
const N_TEST = 4000
/** How far a mean can be dragged from the origin. */
const LIM = BOX - 0.2
const snap = (v: number) => Math.round(Math.min(LIM, Math.max(-LIM, v)) * 100) / 100

/**
 * Two Gaussian classes in the plane with draggable means. LDA fits one pooled covariance and draws a straight
 * boundary; QDA fits one covariance per class and draws a conic.
 */
export function DiscriminantExplorer() {
  const { values: state, set } = useParams({
    n: 40,
    shared: false as boolean,
    sA1: 1,
    sA2: 0.6,
    rA: 0.3,
    sB1: 0.5,
    sB2: 1.4,
    rB: -0.4,
    ax: -1.2,
    ay: -0.4,
    bx: 1.2,
    by: 0.6,
  })
  const tk = useTokens()
  const muA = useMemo((): V => [state.ax, state.ay], [state.ax, state.ay])
  const muB = useMemo((): V => [state.bx, state.by], [state.bx, state.by])

  const covA = covOf(state.sA1, state.sA2, state.rA)
  const covB = state.shared ? covA : covOf(state.sB1, state.sB2, state.rB)
  const [a0, a1, a2] = covA
  const [b0, b1, b2] = covB

  const r = useMemo(
    () =>
      discriminantStudy(
        state.n,
        [muA, muB],
        [
          [a0, a1, a2],
          [b0, b1, b2],
        ],
        GRID,
        N_TEST,
      ),
    [muA, muB, a0, a1, a2, b0, b1, b2, state.n],
  )

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
    [tk],
  )
  const ldaSurface = useMemo(
    () => heatmap(r.ldaZ, { x: GRID, y: GRID, ramp, range: [0, 1], centre: 0.5, label: 'P(class 1 | x)' }),
    [r, ramp],
  )
  const qdaSurface = useMemo(
    () => heatmap(r.qdaZ, { x: GRID, y: GRID, ramp, range: [0, 1], centre: 0.5, label: 'P(class 1 | x)' }),
    [r, ramp],
  )
  const marks = useMemo(
    () =>
      points([
        { name: 'class 0', x: r.trainA.map((p) => p[0]), y: r.trainA.map((p) => p[1]), colour: tk.tab0 },
        {
          name: 'class 1',
          x: r.trainB.map((p) => p[0]),
          y: r.trainB.map((p) => p[1]),
          colour: tk.tab1,
          symbol: 'rect',
        },
        {
          name: 'true means',
          x: [muA[0], muB[0]],
          y: [muA[1], muB[1]],
          colour: tk.fg,
          symbol: 'diamond',
          size: 16,
        },
      ]),
    [r, muA, muB, tk],
  )
  const build = useCallback(
    (surface: typeof ldaSurface) => (fig: Figure) =>
      cartesian([surface, marks], {
        figure: fig,
        x: { label: 'x₁', limits: [-BOX, BOX] },
        y: { label: 'x₂', limits: [-BOX, BOX] },
      }),
    [marks],
  )
  const buildLda = useMemo(() => build(ldaSurface), [build, ldaSurface])
  const buildQda = useMemo(() => build(qdaSurface), [build, qdaSurface])

  const handles = (
    <DraggablePoints
      points={[muA, muB]}
      labels={['mean of class 0', 'mean of class 1']}
      colour={tk.tab2}
      constrain={chain(inBox([-LIM, LIM], [-LIM, LIM]))}
      onChange={(pts) => {
        const [a, b] = pts
        if (a && (a[0] !== muA[0] || a[1] !== muA[1])) set({ ax: snap(a[0]), ay: snap(a[1]) })
        if (b && (b[0] !== muB[0] || b[1] !== muB[1])) set({ bx: snap(b[0]), by: snap(b[1]) })
      }}
    />
  )
  const sd = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField label={label} value={value} onChange={onChange} min={0.3} max={2} step={0.05} />
  )
  const corr = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField label={label} value={value} onChange={onChange} min={-0.9} max={0.9} step={0.05} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Linear and quadratic discriminant analysis"
      caption="Two Gaussian classes with equal priors; the diamonds are their true means, and both can be dragged on either chart. Shading is the fitted posterior probability of class 1. LDA pools the two sample covariances into one, so its boundary (where the shading is neutral) is a straight line. QDA fits a covariance per class and its boundary is a conic. When the true covariances differ, QDA approaches the Bayes error and LDA does not. With few points per class or a shared true covariance, QDA's extra parameters only add variance. Test errors use 4,000 fresh points."
      controls={
        <>
          <NumberField
            label="points per class"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={300}
            step={1}
            integer
            ladder={[10, 40, 100, 300]}
          />
          <Toggle label="shared true covariance" value={state.shared} onChange={(v) => set({ shared: v })} />
          {sd('class 0: sd of x₁', state.sA1, (v) => set({ sA1: v }))}
          {sd('class 0: sd of x₂', state.sA2, (v) => set({ sA2: v }))}
          {corr('class 0: correlation', state.rA, (v) => set({ rA: v }))}
          {!state.shared && (
            <>
              {sd('class 1: sd of x₁', state.sB1, (v) => set({ sB1: v }))}
              {sd('class 1: sd of x₂', state.sB2, (v) => set({ sB2: v }))}
              {corr('class 1: correlation', state.rB, (v) => set({ rB: v }))}
            </>
          )}
        </>
      }
      readouts={[
        { label: 'LDA test error', value: formatNumber(r.ldaErr) },
        { label: 'QDA test error', value: formatNumber(r.qdaErr) },
        { label: 'Bayes error', value: formatNumber(r.bayesErr) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">LDA: one pooled covariance</p>
          <ResponsiveChart aspect={1} build={buildLda} overlay={handles} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">QDA: one covariance per class</p>
          <ResponsiveChart aspect={1} build={buildQda} overlay={handles} />
        </div>
      </div>
    </FigureFrame>
  )
}
