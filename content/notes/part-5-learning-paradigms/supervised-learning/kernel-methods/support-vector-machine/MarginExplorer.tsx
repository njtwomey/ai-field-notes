import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linearKernel, trainSvm, type Point } from '../_shared/svm'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const N = 50
const BOX = 4
const RANGE: [number, number] = [-BOX, BOX]

/** The part of the line w·x + b = c inside the plotting box, or nothing if the line misses it. */
function clipLine(w: Point, b: number, c: number): { x: number[]; y: number[] } {
  const pts: Point[] = []
  if (Math.abs(w[1]) > 1e-12) {
    for (const x of RANGE) {
      const y = (c - b - w[0] * x) / w[1]
      if (y >= -BOX && y <= BOX) pts.push([x, y])
    }
  }
  if (Math.abs(w[0]) > 1e-12) {
    for (const y of RANGE) {
      const x = (c - b - w[1] * y) / w[0]
      if (x >= -BOX && x <= BOX) pts.push([x, y])
    }
  }
  pts.sort((p, q) => p[0] - q[0] || p[1] - q[1])
  return pts.length >= 2 ? { x: [pts[0][0], pts.at(-1)![0]], y: [pts[0][1], pts.at(-1)![1]] } : { x: [], y: [] }
}

/** A linear soft-margin SVM on two Gaussian clouds: boundary, margins and support vectors as C varies. */
export function MarginExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ gap: 1.2, C: 1, seed: 3 })
  const { C } = values

  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, values.seed))
    const x: Point[] = []
    const y: number[] = []
    for (let i = 0; i < N; i++) {
      const label = i < N / 2 ? -1 : 1
      x.push([label * values.gap * 0.7 + 0.9 * item(g.normal([])), label * values.gap * 0.7 + 0.9 * item(g.normal([]))])
      y.push(label)
    }
    return { x, y }
  }, [values.gap, values.seed])

  const r = useMemo(() => {
    const fit = trainSvm(data.x, data.y, C, linearKernel)
    const w: Point = [0, 0]
    fit.alpha.forEach((a, i) => {
      w[0] += a * data.y[i] * data.x[i][0]
      w[1] += a * data.y[i] * data.x[i][1]
    })
    const norm = Math.hypot(w[0], w[1])
    const margins = data.x.map((p, i) => data.y[i] * (w[0] * p[0] + w[1] * p[1] + fit.b))
    const sv = fit.alpha.map((a, i) => (a > 1e-6 ? i : -1)).filter((i) => i >= 0)
    const errors = margins.filter((m) => m < 0).length
    const hinge = margins.reduce((s, m) => s + Math.max(0, 1 - m), 0)
    return { fit, w, norm, sv, errors, hinge, atBound: sv.filter((i) => fit.alpha[i] > C * (1 - 1e-6)).length }
  }, [data, C])

  const build = useCallback(
    (fig: Figure) => {
      const of = (s: number) => data.x.filter((_, i) => (data.y[i] > 0 ? 1 : -1) === s)
      const [neg, pos] = [of(-1), of(1)]
      return cartesian(
        [
          lines([
            { name: 'w·x + b = 0', ...clipLine(r.w, r.fit.b, 0), colour: t.fg, width: 2 },
            { name: 'w·x + b = +1', ...clipLine(r.w, r.fit.b, 1), colour: t.tab1, dash: 'dashed' },
            { name: 'w·x + b = −1', ...clipLine(r.w, r.fit.b, -1), colour: t.tab0, dash: 'dashed' },
          ]),
          // The diamonds go under the class markers, so each support vector keeps its class colour inside the diamond.
          points([
            {
              name: 'support vectors',
              x: r.sv.map((i) => data.x[i][0]),
              y: r.sv.map((i) => data.x[i][1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 15,
            },
          ]),
          points([
            { name: 'class −1', x: neg.map((p) => p[0]), y: neg.map((p) => p[1]), colour: t.tab0 },
            { name: 'class +1', x: pos.map((p) => p[0]), y: pos.map((p) => p[1]), colour: t.tab1, symbol: 'rect' },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: RANGE }, y: { label: 'x₂', limits: RANGE } },
      )
    },
    [data, r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The maximum-margin boundary and its support vectors"
      caption="Two classes of 25 points each. The solid line is the decision boundary $\wvec^\top \xvec + b = 0$ and the dashed lines are the margins $\wvec^\top \xvec + b = \pm 1$. Diamonds mark the support vectors, the points with $\alpha_i > 0$: those on the margin, inside it, or misclassified. Only they determine the boundary. A small $C$ tolerates margin violations cheaply, so the margin is wide and many points are support vectors. A large $C$ penalises violations heavily, the margin narrows, and with separable data the solution approaches the hard-margin SVM."
      controls={
        <>
          <NumberField
            label="class separation"
            value={values.gap}
            onChange={(v) => set({ gap: v })}
            min={0}
            max={2.5}
            step={0.05}
          />
          <NumberField
            label="C (penalty on slack)"
            value={values.C}
            onChange={(v) => set({ C: v })}
            min={0.01}
            max={1000}
            log
            ladder={[0.01, 0.1, 1, 10, 100, 1000]}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'support vectors', value: `${r.sv.length} (${r.atBound} at αᵢ = C)` },
        { label: 'margin width 2/‖w‖', value: formatNumber(2 / r.norm) },
        { label: 'training errors', value: String(r.errors) },
        { label: 'total hinge loss Σξᵢ', value: formatNumber(r.hinge) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
