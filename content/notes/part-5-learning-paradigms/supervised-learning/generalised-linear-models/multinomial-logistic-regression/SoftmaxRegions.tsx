import { useCallback, useMemo } from 'react'
import { cartesian, decisionRegions, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { BOX, G, softmaxStudy } from '../_shared/softmax'

const LIMIT = BOX - 0.5
const snap = (v: number) => Number((Math.round(Math.min(LIMIT, Math.max(-LIMIT, v)) / 0.05) * 0.05).toFixed(2))

/** Three Gaussian blobs, a softmax regression fitted to them by Newton's method, and its decision regions. */
export function SoftmaxRegions() {
  const t = useTokens()
  const { values, set } = useParams({
    c1x: -1.5,
    c1y: -1,
    c2x: 1.5,
    c2y: -1,
    c3x: 0,
    c3y: 1.5,
    sd: 1,
    n: 50,
    alpha: 0,
    seed: 1,
  })
  const { c1x, c1y, c2x, c2y, c3x, c3y, sd, n, alpha, seed } = values
  const centres = useMemo(
    (): [number, number][] => [
      [c1x, c1y],
      [c2x, c2y],
      [c3x, c3y],
    ],
    [c1x, c1y, c2x, c2y, c3x, c3y],
  )
  const r = useMemo(() => softmaxStudy({ centres, sd, n, alpha, seed }), [centres, sd, n, alpha, seed])
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          decisionRegions(r.probabilities, { x: G, y: G, colours, opacity: 0.6 }),
          points(
            r.classes
              .map((c, k) => ({ name: `class ${k + 1}`, x: c.x1, y: c.x2, colour: colours[k] ?? t.fg, size: 5 }))
              .filter((s) => s.x.length > 0),
          ),
          points([
            {
              x: centres.map((c) => c[0]),
              y: centres.map((c) => c[1]),
              symbol: 'none',
              labels: ['centre 1', 'centre 2', 'centre 3'],
              labelOffset: [10, -12],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      ),
    [r, centres, colours],
  )

  const w = (k: number) => `(${formatNumber(r.coef[k]?.[0] ?? 0)}, ${formatNumber(r.coef[k]?.[1] ?? 0)})`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decision regions of a softmax regression"
      caption={
        <>
          Three Gaussian blobs and the multinomial logistic regression fitted to them by Newton&apos;s method. Each
          point of the plane takes the colour of its most probable class, faded towards the background where the largest
          probability is near 1/3; the edges between regions are straight lines, because the log-odds of any two classes
          are linear in x. Drag the three centres. With no penalty, class 1 is the baseline and its weights are zero.
          Pull the blobs apart until they separate: the weights grow without bound and the cross-entropy falls to zero.
          A small ridge penalty α keeps the weights finite and gives every class its own weights.
        </>
      }
      controls={
        <>
          <NumberField
            label="spread of each blob"
            value={sd}
            onChange={(v) => set({ sd: v })}
            min={0.2}
            max={2.5}
            step={0.05}
            ladder={[0.4, 1, 2]}
          />
          <NumberField
            label="points per class"
            value={n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={400}
            integer
            ladder={[10, 50, 200]}
          />
          <NumberField
            label="ridge penalty α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={10}
            step={0.001}
            ladder={[0, 0.01, 0.1, 1]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'Newton iterations', value: r.converged ? String(r.iterations) : `> ${r.iterations}` },
        { label: 'training accuracy', value: formatNumber(r.accuracy, { digits: 3 }) },
        { label: 'mean cross-entropy', value: formatNumber(r.crossEntropy, { digits: 3 }) },
        { label: 'weight norm ‖W‖', value: formatNumber(r.weightNorm, { digits: 3 }) },
        { label: 'w₁, w₂, w₃', value: `${w(0)}, ${w(1)}, ${w(2)}` },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggablePoints
            points={centres}
            constrain={inBox([-LIMIT, LIMIT], [-LIMIT, LIMIT])}
            onChange={(pts) => {
              const [a, b, c] = pts
              if (a && b && c)
                set({
                  c1x: snap(a[0]),
                  c1y: snap(a[1]),
                  c2x: snap(b[0]),
                  c2y: snap(b[1]),
                  c3x: snap(c[0]),
                  c3y: snap(c[1]),
                })
            }}
            colour={t.fg}
            labels={['centre of class 1', 'centre of class 2', 'centre of class 3']}
          />
        }
      />
    </FigureFrame>
  )
}
