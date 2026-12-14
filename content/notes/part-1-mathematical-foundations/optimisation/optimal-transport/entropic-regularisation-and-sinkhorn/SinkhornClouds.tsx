import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cartesian, heatmap, type Layer, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { costMatrix, hungarian, sinkhorn, type Pt } from '../_shared/ot'

const N = 7
const RANGE: [number, number] = [-2.5, 2.5]
const IDX = Array.from({ length: N }, (_, i) => i + 1)
const UNIFORM = new Array(N).fill(1 / N)

function initial(): { src: Pt[]; tgt: Pt[] } {
  const r = new Generator(11)
  const src: Pt[] = IDX.map(() => [-1.1 + 0.55 * item(r.normal([])), 0.2 + 0.7 * item(r.normal([]))])
  const tgt: Pt[] = IDX.map(() => [1.1 + 0.45 * item(r.normal([])), -0.1 + 0.8 * item(r.normal([]))])
  const clip = (p: Pt): Pt => [clampR(p[0]), clampR(p[1])]
  return { src: src.map(clip), tgt: tgt.map(clip) }
}

const clampR = (v: number) => Math.min(Math.max(v, RANGE[0] + 0.1), RANGE[1] - 0.1)
const START = initial()

/**
 * Seven source and seven target points with equal masses. The exact plan is a matching (Hungarian algorithm). The
 * entropic plan after k Sinkhorn iterations spreads each point's mass over several targets as ε grows.
 */
export function SinkhornClouds() {
  const tokens = useTokens()
  const src = START.src
  const [tgt, setTgt] = useState<Pt[]>(START.tgt)
  const { values: state, set } = useParams({ eps: 0.1, iters: 30, showExact: true as boolean })
  const { eps, iters, showExact } = state

  const C = useMemo(() => costMatrix(src, tgt, 2), [src, tgt])
  const exact = useMemo(() => {
    const col = hungarian(C)
    return { col, cost: col.reduce((s, j, i) => s + C[i][j], 0) / N }
  }, [C])
  const sk = useMemo(() => sinkhorn(UNIFORM, UNIFORM, C, eps, iters), [C, eps, iters])

  const buildClouds = useCallback(
    (fig: Figure) => {
      // Sinkhorn links: every pair that carries at least 10 % of a source point's mass, as one broken line.
      const links = { x: [] as number[], y: [] as number[] }
      sk.P.forEach((row, i) =>
        row.forEach((v, j) => {
          if (v * N >= 0.1) {
            links.x.push(src[i][0], tgt[j][0], NaN)
            links.y.push(src[i][1], tgt[j][1], NaN)
          }
        }),
      )
      const layers: Layer[] = [
        lines([{ ...links, colour: tokens.muted, width: 1 }]),
        points([{ name: 'source points', x: src.map((p) => p[0]), y: src.map((p) => p[1]), colour: tokens.tab0 }]),
      ]
      if (showExact) {
        layers.push(
          vectorField(
            exact.col.map((j, i) => ({ from: src[i], to: tgt[j], magnitude: 1 })),
            { colour: tokens.fg, head: 8, width: 1.5 },
          ),
        )
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: RANGE },
        y: { label: 'x₂', limits: RANGE },
      })
    },
    [sk, src, tgt, showExact, exact, tokens],
  )

  // Rows of the matrix show where each source point's mass goes, as fractions of that point's mass.
  const plan = useMemo(
    () =>
      heatmap(
        sk.P.map((row) => row.map((v) => v * N)),
        { x: IDX, y: IDX, smooth: 'cells', range: [0, 1], ramp: palette.sequential, label: 'share of source mass' },
      ),
    [sk],
  )
  const buildPlan = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          plan,
          ...(showExact
            ? [
                points([
                  {
                    name: 'exact matching',
                    x: exact.col.map((j) => j + 1),
                    y: IDX,
                    colour: tokens.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: 'target j' }, y: { label: 'source i' } },
      ),
    [plan, showExact, exact, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exact matching against the entropic plan"
      caption="Blue points are sources; orange points are targets, and each target can be dragged. Arrows show the exact optimal matching; grey lines join pairs that carry at least 10% of a source point's mass under the Sinkhorn plan. The matrix shows the Sinkhorn plan, row $i$ being where source point $i$ sends its mass; diamonds mark the exact matching. Small $\varepsilon$ gives a plan close to the matching but needs more iterations; large $\varepsilon$ blurs every row towards uniform. Step the iterations up from 0 to watch the row sums converge."
      controls={
        <>
          <NumberField
            label="ε"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.01}
            max={3}
            log
            ladder={[0.01, 0.03, 0.1, 0.3, 1]}
          />
          <NumberField
            label="Sinkhorn iterations"
            value={iters}
            onChange={(v) => set({ iters: v })}
            min={0}
            max={100}
            integer
            ladder={[0, 1, 5, 30, 100]}
          />
          <Toggle label="show exact matching" value={showExact} onChange={(on) => set({ showExact: on })} />
        </>
      }
      readouts={[
        { label: 'exact cost W₂²', value: formatNumber(exact.cost) },
        { label: 'Sinkhorn transport cost ⟨C, P⟩', value: formatNumber(sk.cost) },
        { label: 'row-sum error ‖P1 − a‖₁', value: formatNumber(sk.marginalError) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          square
          build={buildClouds}
          overlay={
            <DraggablePoints
              points={tgt}
              onChange={(pts) => setTgt(pts.map((p): Pt => [clampR(p[0]), clampR(p[1])]))}
              colour={tokens.tab1}
              labels={tgt.map((_, j) => `target ${j + 1}`)}
            />
          }
        />
        <ResponsiveChart aspect={0.95} build={buildPlan} />
      </div>
    </FigureFrame>
  )
}
