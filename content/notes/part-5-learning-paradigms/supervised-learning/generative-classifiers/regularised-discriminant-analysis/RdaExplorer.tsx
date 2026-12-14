import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { bestCell, RDA_GRID, rdaRegions, rdaStudy } from '../_shared/rda'

const LIM = 4.5
const AXIS = Array.from(toFlat(linspace(-LIM, LIM, 61)))
const round1 = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 10) / 10

/**
 * Friedman's regularised discriminant analysis over its two parameters: the cross-validated error and the error on
 * fresh points at every (α, γ) on a grid, a draggable (α, γ) shared by both maps, and the decision regions it gives.
 */
export function RdaExplorer() {
  const { values: s, set } = useParams({ n: 10, sample: 1, alpha: 0.5, gamma: 0.2 })
  const t = useTokens()
  const study = useMemo(() => rdaStudy(s.n, s.sample), [s.n, s.sample])
  const bestCv = useMemo(() => bestCell(study.cv), [study])
  const bestTest = useMemo(() => bestCell(study.test), [study])
  const ai = Math.round(s.alpha * 10)
  const gi = Math.round(s.gamma * 10)
  const regions = useMemo(() => rdaRegions(study.train, s.alpha, s.gamma, AXIS), [study, s.alpha, s.gamma])

  const top = Math.max(...study.cv.flat(), ...study.test.flat())
  const errorMap = useCallback(
    (z: number[][], best: { alpha: number; gamma: number }, what: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: RDA_GRID,
            y: RDA_GRID,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, top],
            label: 'error',
            cellText: (v, row, col) => `α = ${RDA_GRID[col]}, γ = ${RDA_GRID[row]}: ${what} ${v.toFixed(3)}`,
          }),
          points([{ name: 'lowest', x: [best.alpha], y: [best.gamma], colour: t.fg, symbol: 'diamond', size: 14 }]),
        ],
        {
          figure: fig,
          x: { label: 'α (0 pooled, 1 per class)', limits: [-0.05, 1.05] },
          y: { label: 'γ (towards scaled identity)', limits: [-0.05, 1.05] },
        },
      ),
    [t, top],
  )
  const buildCv = useMemo(() => errorMap(study.cv, bestCv, 'CV error'), [errorMap, study, bestCv])
  const buildTest = useMemo(() => errorMap(study.test, bestTest, 'test error'), [errorMap, study, bestTest])

  const buildRegions = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2]
      const byClass = [0, 1, 2].map((c) => study.train.x.filter((_, i) => study.train.y[i] === c))
      return cartesian(
        [
          heatmap(regions, {
            x: AXIS,
            y: AXIS,
            smooth: 'cells',
            ramp: colours,
            range: [0, 2],
            colourBar: false,
            opacity: 0.35,
          }),
          ...[0, 1, 2].map((c) =>
            contours(
              regions.map((r) => r.map((v) => (v === c ? 1 : 0))),
              { x: AXIS, y: AXIS, levels: [0.5], colour: t.fg, labels: false, width: 1 },
            ),
          ),
          points(
            byClass.map((rows, c) => ({
              name: `class ${c}`,
              x: rows.map((r) => r[0]),
              y: rows.map((r) => r[1]),
              colour: colours[c],
              symbol: (['circle', 'rect', 'triangle'] as const)[c],
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-LIM, LIM] },
          y: { label: 'x₂', limits: [-LIM, LIM] },
        },
      )
    },
    [regions, study, t],
  )

  const handle = (
    <DraggablePoints
      points={[[s.alpha, s.gamma]]}
      labels={['alpha and gamma']}
      colour={t.tab3}
      constrain={chain(onGrid(0.1), inBox([0, 1], [0, 1]))}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ alpha: round1(p[0]), gamma: round1(p[1]) })
      }}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Regularised discriminant analysis over $\alpha$ and $\gamma$"
      caption="Three Gaussian classes with unequal covariances and a small training sample. The left map is the 5-fold cross-validated error of RDA at each $(\alpha, \gamma)$; the middle map is its error on 3,000 fresh points, which a practitioner never sees, accurate to about $\pm 0.005$. Diamonds mark the lowest cell of each map. Drag the handle on either map to choose $(\alpha, \gamma)$; the right panel shows that fit's decision regions. The corners are named rules: (0, 0) is LDA, (1, 0) is QDA, (0, 1) is nearest mean with prior offsets. Change the sample to see how far the cross-validated choice moves between training sets of the same size."
      controls={
        <>
          <NumberField
            label="points per class"
            value={s.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={100}
            step={1}
            integer
            ladder={[5, 10, 20, 50, 100]}
          />
          <NumberField
            label="sample"
            value={s.sample}
            onChange={(v) => set({ sample: v })}
            min={1}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'α, γ', value: `${s.alpha.toFixed(1)}, ${s.gamma.toFixed(1)}` },
        { label: 'CV error', value: formatNumber(study.cv[gi][ai]) },
        { label: 'test error', value: formatNumber(study.test[gi][ai]) },
        {
          label: 'test error of the CV choice',
          value: formatNumber(study.test[Math.round(bestCv.gamma * 10)][Math.round(bestCv.alpha * 10)]),
        },
        { label: 'Bayes error', value: formatNumber(study.bayes) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">Cross-validated error</p>
          <ResponsiveChart aspect={1} build={buildCv} overlay={handle} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">Error on fresh points</p>
          <ResponsiveChart aspect={1} build={buildTest} overlay={handle} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">Decision regions at (α, γ)</p>
          <ResponsiveChart square build={buildRegions} />
        </div>
      </div>
    </FigureFrame>
  )
}
