import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  angleBetween,
  errorRate,
  fitAll,
  type Line,
  makeProblem,
  marginLosses,
  MODELS,
  type PerceptronVariant,
} from '../_shared/linear-classifiers'

const BOX = 6.5
const MARGINS = toFlat(linspace(-2.5, 2.5, 201))
/** Three extra class-1 points, far on the class-1 side of the Bayes boundary. */
const EXTRA_START: [number, number][] = [
  [5.5, -1],
  [5.5, -2.5],
  [5, -4],
]
const VARIANTS: { value: PerceptronVariant; label: string }[] = [
  { value: 'plain', label: 'last weights' },
  { value: 'averaged', label: 'averaged' },
]
const clamp = (v: number) => Math.min(BOX - 0.3, Math.max(-BOX + 0.3, v))

/** The part of the line w·x + b = 0 inside the box, as two end points (none if it misses the box). */
function segment({ w: [w1, w2], b }: Line): { x: number[]; y: number[] } {
  if (Math.abs(w2) >= Math.abs(w1)) {
    if (w2 === 0) return { x: [], y: [] }
    return { x: [-BOX, BOX], y: [-BOX, BOX].map((a) => -(b + w1 * a) / w2) }
  }
  return { x: [-BOX, BOX].map((c) => -(b + w2 * c) / w1), y: [-BOX, BOX] }
}

/**
 * Logistic regression, the linear SVM, LDA and the perceptron fitted to one sample of two Gaussian classes with a
 * shared covariance, beside the Bayes boundary of the generating model, and the four losses against the margin.
 */
export function FourBoundaries() {
  const t = useTokens()
  const { values, set } = useParams({
    separation: 2.31,
    prevalence: 0.5,
    n: 200,
    variant: 'plain' as PerceptronVariant,
    extra: false as boolean,
    seed: 1,
  })
  const [extra, setExtra] = useState<[number, number][]>(EXTRA_START)
  const colours = useMemo(() => ({ logistic: t.tab0, svm: t.tab1, lda: t.tab2, perceptron: t.tab3 }), [t])

  const problem = useMemo(
    () => makeProblem(values.seed, values.n, values.separation, values.prevalence),
    [values.seed, values.n, values.separation, values.prevalence],
  )
  const fits = useMemo(() => {
    const x = values.extra ? [...problem.x, ...extra] : problem.x
    const y = values.extra ? [...problem.y, ...extra.map(() => 1)] : problem.y
    return fitAll(x, y, values.variant, values.seed)
  }, [problem, extra, values.extra, values.variant, values.seed])
  const scores = useMemo(
    () =>
      MODELS.map(({ name, label }) => ({
        label,
        error: errorRate(fits[name], problem.test.x, problem.test.y),
        angle: angleBetween(fits[name], problem.bayes),
      })),
    [fits, problem],
  )
  const bayesError = useMemo(() => errorRate(problem.bayes, problem.test.x, problem.test.y), [problem])
  const losses = useMemo(() => marginLosses(MARGINS), [])

  const buildData = useCallback(
    (fig: Figure) => {
      const cls = (k: number) => problem.x.filter((_, i) => problem.y[i] === k)
      const shown = values.extra ? extra : []
      return cartesian(
        [
          points([
            {
              name: 'class 0',
              x: cls(0).map((p) => p[0]),
              y: cls(0).map((p) => p[1]),
              colour: t.muted,
              symbol: 'emptyCircle',
              size: 6,
            },
            {
              name: 'class 1',
              x: cls(1).map((p) => p[0]),
              y: cls(1).map((p) => p[1]),
              colour: t.muted,
              size: 6,
              opacity: 0.8,
            },
            ...(shown.length > 0
              ? [
                  {
                    name: 'extra class-1 points',
                    x: shown.map((p) => p[0]),
                    y: shown.map((p) => p[1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 11,
                  },
                ]
              : []),
          ]),
          lines([
            { name: 'Bayes boundary', ...segment(problem.bayes), colour: t.fg, dash: 'dashed', width: 1.5 },
            ...MODELS.map(({ name, label }) => ({
              name: label,
              ...segment(fits[name]),
              colour: colours[name],
              width: 2,
            })),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      )
    },
    [problem, fits, extra, values.extra, colours, t],
  )

  const buildLosses = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '0–1 loss',
              x: [-2.5, 0, 0, 2.5],
              y: [1, 1, 0, 0],
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'logistic', x: MARGINS, y: losses.logistic, colour: colours.logistic, width: 2 },
            { name: 'hinge (SVM)', x: MARGINS, y: losses.svm, colour: colours.svm, width: 2 },
            { name: 'squared (LDA direction)', x: MARGINS, y: losses.lda, colour: colours.lda, width: 2 },
            { name: 'perceptron', x: MARGINS, y: losses.perceptron, colour: colours.perceptron, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'margin m = t f(x)', limits: [-2.5, 2.5] }, y: { label: 'loss', limits: [0, 4] } },
      ),
    [losses, colours, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four linear classifiers on one dataset"
      caption="Left: two Gaussian classes with covariance $\begin{pmatrix} 1 & 0.5 \\ 0.5 & 1 \end{pmatrix}$ whose means lie on the $x_1$ axis, $\Delta$ apart in Mahalanobis distance; class 0 hollow, class 1 filled. Logistic regression and the linear SVM (both $C = 1$), LDA and the perceptron (20 shuffled passes) are fitted to the sample; the dashed line is the Bayes boundary of the generating model. Readouts give each method's error on 20 000 fresh points and the angle between its normal and the Bayes normal. Switch on the extra points and drag the three diamonds: far on the correct side they move only LDA; dragged deep into class 0 they pull every method, the SVM least. Right: each method's loss against the margin of one example."
      controls={
        <>
          <NumberField
            label="separation Δ (Mahalanobis)"
            value={values.separation}
            onChange={(v) => set({ separation: v })}
            min={0.5}
            max={6}
            step={0.01}
          />
          <NumberField
            label="share of class 1"
            value={values.prevalence}
            onChange={(v) => set({ prevalence: v })}
            min={0.02}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="training points"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={2000}
            step={1}
            integer
            ladder={[50, 200, 2000]}
          />
          <Select
            label="perceptron keeps"
            value={values.variant}
            options={VARIANTS}
            onChange={(v) => set({ variant: v })}
          />
          <Toggle label="three extra class-1 points" value={values.extra} onChange={(v) => set({ extra: v })} />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Bayes error', value: formatNumber(bayesError) },
        ...scores.map((s) => ({
          label: `${s.label}: error, angle`,
          value: `${formatNumber(s.error)}, ${formatNumber(s.angle)}°`,
        })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildData}
          overlay={
            values.extra ? (
              <DraggablePoints
                points={extra}
                constrain={inBox([-BOX + 0.3, BOX - 0.3], [-BOX + 0.3, BOX - 0.3])}
                onChange={(pts) => setExtra(pts.map((p): [number, number] => [clamp(p[0]), clamp(p[1])]))}
                colour={t.tab4}
                labels={extra.map((_, i) => `extra point ${i + 1}`)}
              />
            ) : undefined
          }
        />
        <ResponsiveChart square build={buildLosses} />
      </div>
    </FigureFrame>
  )
}
