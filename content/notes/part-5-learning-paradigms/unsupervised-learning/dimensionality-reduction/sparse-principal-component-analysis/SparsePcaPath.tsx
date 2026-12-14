import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pca, sparsePca } from 'omai-engine/decomposition'
import { qr } from 'omai-engine/numerics/linalg'
import { cov } from 'omai-engine/stats'
import { toArray } from 'omai-engine/tensor'
import { centre, gradedFactors, hiddenFactors } from '../_shared/pca-studies'

const DATASETS = [
  { value: 'graded', label: 'two factors, graded loadings (8 features)' },
  { value: 'zou', label: 'three hidden factors of Zou et al. (10 features)' },
] as const
type DataKey = (typeof DATASETS)[number]['value']

/** Feature groups for colouring: one group for the graded data, the three factor blocks for Zou et al.'s data. */
const GROUPS: Record<DataKey, number[]> = { graded: [0, 0, 0, 0, 0, 0, 0, 0], zou: [0, 0, 0, 0, 1, 1, 1, 1, 2, 2] }
const ALPHAS = Array.from({ length: 96 }, (_, i) => i / 100)

type Rows = number[][]
const unit = (v: number[]) => {
  const r = Math.hypot(...v)
  return r > 0 ? v.map((x) => x / r) : v
}
const quad = (a: number[], s: Rows, b: number[]) =>
  a.reduce((t, ai, i) => t + ai * s[i].reduce((u, sij, j) => u + sij * b[j], 0), 0)

export function SparsePcaPath() {
  const { values: fig, set } = useParams({ dataset: 'graded' as DataKey, alpha: 0.3 })
  const t = useTokens()

  const data = useMemo(() => {
    const x = fig.dataset === 'graded' ? gradedFactors(0) : hiddenFactors(0)
    const s = toArray(cov(x, undefined, { rowvar: false, ddof: 0 })) as Rows
    const exact = pca.with({ nComponents: 2 }).fit({ x }).params
    // Variances with divisor n throughout, from the covariance s (omai's explainedVariance divides by n − 1).
    const pcaVariance = exact.components.map((v) => quad(v, s, v))
    return { x, s, exact, pcaVariance, total: s.reduce((acc, row, i) => acc + row[i], 0) }
  }, [fig.dataset])

  /**
   * Two sparse components at each α, ordered by their variance vᵀSv, with the first signed to agree with PCA's first
   * axis. omai orders them by deflated variance (the second measured after removing the first), which can disagree.
   */
  const path = useMemo(
    () =>
      ALPHAS.map((alpha) => {
        const comps = sparsePca
          .with({ nComponents: 2, alpha })
          .fit({ x: data.x })
          .params.components.map(unit)
          .map((v) => ({ v, variance: quad(v, data.s, v) }))
          .sort((a, b) => b.variance - a.variance)
        const pc1 = data.exact.components[0]
        const first = comps[0].v
        const sign = first.reduce((acc, vi, i) => acc + vi * pc1[i], 0) < 0 ? -1 : 1
        return { alpha, comps: [first.map((v) => sign * v), comps[1].v], variances: comps.map((c) => c.variance) }
      }),
    [data],
  )
  const index = Math.min(path.length - 1, Math.max(0, Math.round(fig.alpha * 100)))
  const now = path[index]

  const summary = useMemo(() => {
    const [v1, v2] = now.comps
    const nonzero = (v: number[]) => v.filter((x) => Math.abs(x) > 1e-9).length
    // Adjusted variance (Zou et al.): QR of the score matrix, so correlated components are not counted twice.
    const xc = centre(data.x)
    const scores = xc.map((r) => [v1, v2].map((v) => r.reduce((acc, xi, i) => acc + xi * v[i], 0)))
    const rr = toArray(qr(scores).r) as Rows
    const adjusted = (rr[0][0] ** 2 + rr[1][1] ** 2) / data.x.length
    const corr = quad(v1, data.s, v2) / Math.sqrt(quad(v1, data.s, v1) * quad(v2, data.s, v2))
    return {
      nonzero: [nonzero(v1), nonzero(v2)],
      share: now.variances[0] / data.pcaVariance[0],
      adjusted: adjusted / data.total,
      pcaTwo: (data.pcaVariance[0] + data.pcaVariance[1]) / data.total,
      corr,
    }
  }, [now, data])

  const d = now.comps[0].length
  const groups = GROUPS[fig.dataset]
  const colours = [t.tab0, t.tab1, t.tab2]

  const buildPath = useCallback(
    (f: Figure) => {
      const series = Array.from({ length: d }, (_, j) => ({
        ...(groups.indexOf(groups[j]) === j
          ? {
              name:
                fig.dataset === 'zou'
                  ? `$X_{${j + 1}}$–$X_{${groups.lastIndexOf(groups[j]) + 1}}$`
                  : 'loading of feature $j$',
            }
          : {}),
        x: ALPHAS,
        y: path.map((p) => p.comps[0][j]),
        colour: colours[groups[j]],
        width: 2,
      }))
      return cartesian(
        [
          lines(series),
          points([
            {
              x: Array.from({ length: d }, () => -0.01),
              y: Array.from({ length: d }, (_, j) => path[0].comps[0][j]),
              labels: Array.from({ length: d }, (_, j) => `$x_{${j + 1}}$`),
              symbol: 'none',
              labelOffset: [-14, 0],
              labelColour: t.fgSecondary,
            },
          ]),
        ],
        {
          figure: f,
          title: 'Loadings of the first sparse component',
          x: { label: 'sparsity $\\alpha$', limits: [-0.06, 0.96] },
          y: { label: 'loading', limits: [-0.3, 1.05] },
        },
      )
    },
    [path, d, groups, colours, fig.dataset, t],
  )

  const buildStems = useCallback(
    (f: Figure) => {
      const stems = (v: number[], offset: number, colour: string) =>
        v.map((vj, j) => ({ x: [j + 1 + offset, j + 1 + offset], y: [0, vj], colour, width: 3 }))
      const [v1, v2] = now.comps
      const js = v1.map((_, j) => j + 1)
      return cartesian(
        [
          lines([
            ...stems(v1, -0.12, t.tab0),
            ...stems(v2, 0.12, t.tab3),
            { x: [0.4, d + 0.6], y: [0, 0], colour: t.muted, width: 1 },
          ]),
          points([
            { name: 'first sparse component', x: js.map((j) => j - 0.12), y: v1, colour: t.tab0, size: 7 },
            { name: 'second sparse component', x: js.map((j) => j + 0.12), y: v2, colour: t.tab3, size: 7 },
          ]),
        ],
        {
          figure: f,
          title: `Both components at $\\alpha = ${formatNumber(fig.alpha)}$`,
          legend: true,
          x: { label: 'feature', limits: [0.4, d + 0.6], ticks: { interval: 1 } },
          y: { label: 'loading', limits: [-1.05, 1.05] },
        },
      )
    },
    [now, d, fig.alpha, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sparse PCA: loadings against the sparsity level"
      controls={<Select label="data" value={fig.dataset} options={DATASETS} onChange={(dataset) => set({ dataset })} />}
      readouts={[
        { label: 'non-zero loadings (first, second)', value: `${summary.nonzero[0]}, ${summary.nonzero[1]} of ${d}` },
        { label: "first component's variance / PCA's", value: formatNumber(summary.share) },
        {
          label: 'adjusted variance of two components (PCA)',
          value: `${formatNumber(summary.adjusted)} (${formatNumber(summary.pcaTwo)})`,
        },
        { label: 'correlation of the two score vectors', value: formatNumber(summary.corr) },
      ]}
      caption="omai's sparsePca finds each component by a thresholded power iteration: soft-threshold the loadings at $\alpha$ times the largest one, renormalise, repeat, then deflate the data. At $\alpha = 0$ it is PCA. Left: the loadings of the first sparse component as $\alpha$ grows, one line per feature (coloured by factor block on Zou, Hastie and Tibshirani's data); drag the vertical line to set $\alpha$. Right: the first (blue) and second (yellow) components at the chosen $\alpha$. On the graded data the smallest loadings leave one at a time, and the first component keeps 92% of PCA's first variance with 5 of 8 features at $\alpha = 0.3$. On Zou, Hastie and Tibshirani's data, PCA's first axis mixes all three factors; sparse PCA separates the $X_1$–$X_4$ block from the others by $\alpha = 0.3$. The adjusted variance counts the two components' shared variance once, by a QR factorisation of their scores. At large $\alpha$ the components swap order or jump to other features: the problem is not convex."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart
          aspect={360 / 300}
          build={buildPath}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={fig.alpha}
              onChange={(x) => set({ alpha: Math.min(0.95, Math.max(0, Math.round(x * 100) / 100)) })}
              min={0}
              max={0.95}
              step={0.01}
              label="α"
            />
          }
        />
        <ResponsiveChart aspect={360 / 300} build={buildStems} />
      </div>
    </FigureFrame>
  )
}
