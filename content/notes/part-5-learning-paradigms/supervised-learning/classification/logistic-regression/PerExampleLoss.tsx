import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { expit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Label = '1' | '0'
const LABELS: { value: Label; label: string }[] = [
  { value: '1', label: 'y = 1' },
  { value: '0', label: 'y = 0' },
]

const Z_MIN = -6
const Z_MAX = 6
const GRID = toFlat(linspace(Z_MIN, Z_MAX, 241))
const P_GRID = toFlat(expit(GRID))
const STEP = 0.05
const snap = (v: number) => Number((Math.round(Math.min(Z_MAX, Math.max(Z_MIN, v)) / STEP) * STEP).toFixed(2))

/** The cross-entropy ℓ(z) = log(1 + e^z) − yz of one example at each score in zs, from the engine's loss on logits. */
const crossEntropy = (zs: readonly number[], y: number) =>
  toFlat(
    binaryCrossEntropyWithLogits(
      zs,
      zs.map(() => y),
      { reduction: 'none' },
    ),
  )

/**
 * One example's cross-entropy ℓ(z) = log(1 + e^z) − yz as a function of its score z, with ℓ′ = σ(z) − y and
 * ℓ″ = σ(z)(1 − σ(z)). The quadratic model at the chosen score is the one Newton's method minimises; its minimiser is
 * the IRLS working response.
 */
export function PerExampleLoss() {
  const t = useTokens()
  const { values, set } = useParams({ label: '1' as Label, score: -2 })
  const y = values.label === '1' ? 1 : 0
  const z0 = values.score
  const p = item(expit(z0))
  const l0 = crossEntropy([z0], y)[0]
  const g = p - y
  const h = p * (1 - p)
  const working = z0 - g / h

  const curves = useMemo(
    () => ({
      loss: crossEntropy(GRID, y),
      gradient: P_GRID.map((q) => q - y),
      curvature: P_GRID.map((q) => q * (1 - q)),
    }),
    [y],
  )

  const build = useCallback(
    (fig: Figure) => {
      const model = GRID.map((z) => l0 + g * (z - z0) + 0.5 * h * (z - z0) ** 2)
      const shown = working >= Z_MIN && working <= Z_MAX
      return cartesian(
        [
          lines([
            { name: 'loss ℓ(z)', x: GRID, y: curves.loss, colour: t.tab0 },
            { name: 'gradient ℓ′(z) = σ(z) − y', x: GRID, y: curves.gradient, colour: t.tab1 },
            { name: 'curvature ℓ″(z) = σ(z)(1 − σ(z))', x: GRID, y: curves.curvature, colour: t.tab2 },
            { name: 'quadratic model at z', x: GRID, y: model, colour: t.tab3, dash: 'dashed' },
          ]),
          ...(shown
            ? [
                points([
                  {
                    name: 'working response',
                    x: [working],
                    y: [l0 - (0.5 * g * g) / h],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 16,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: 'score z', limits: [Z_MIN, Z_MAX] }, y: { label: 'value', limits: [-1.1, 4] } },
      )
    },
    [curves, l0, z0, g, h, working, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One example: loss, gradient and curvature"
      caption="The cross-entropy of a single example as a function of its score $z = \wvec^\top \xvec$, with its first and second derivatives. Drag the vertical line, or use the slider, to move the score. The dashed curve is the quadratic model that Newton's method minimises at that score. The diamond is its minimiser, the IRLS working response $z + (y - p)/(p(1 - p))$. A confidently wrong example ($y = 1$, $z$ far below 0) has gradient near $-1$ but curvature near 0, so its quadratic model is almost flat and its working response lies far away. A confidently right example has both near 0."
      controls={
        <>
          <Choice label="label y" value={values.label} options={LABELS} onChange={(v) => set({ label: v })} />
          <NumberField
            label="score z"
            value={z0}
            onChange={(v) => set({ score: v })}
            min={Z_MIN}
            max={Z_MAX}
            step={STEP}
          />
        </>
      }
      readouts={[
        { label: 'p = σ(z)', value: formatNumber(p) },
        { label: 'loss', value: formatNumber(l0) },
        { label: 'gradient p − y', value: formatNumber(g) },
        { label: 'curvature p(1 − p)', value: formatNumber(h) },
        { label: 'working response', value: Math.abs(working) < 1e6 ? formatNumber(working) : '∞' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="x"
            value={z0}
            min={Z_MIN}
            max={Z_MAX}
            step={STEP}
            label="score z"
            onChange={(v) => set({ score: snap(v) })}
          />
        }
      />
    </FigureFrame>
  )
}
