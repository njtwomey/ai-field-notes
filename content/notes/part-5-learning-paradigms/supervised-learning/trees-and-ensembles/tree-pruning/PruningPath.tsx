import { useCallback, useMemo } from 'react'
import { band, cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { prunedRegions, pruningStudy, subtreeAt } from '../_shared/pruning'

const GX = Array.from({ length: 61 }, (_, i) => -1.6 + (4.2 * i) / 60)
const GY = Array.from({ length: 61 }, (_, i) => -1.2 + (3 * i) / 60)

/** Steps of a quantity that is constant on each interval [x_k, x_{k+1}) of the path, ending at xEnd. */
function steps(xs: readonly number[], ys: readonly number[], xEnd: number): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  xs.forEach((v, k) => {
    x.push(v, k + 1 < xs.length ? xs[k + 1] : xEnd)
    y.push(ys[k], ys[k])
  })
  return { x, y }
}

/** Weakest-link pruning of a tree grown to purity: the path of subtrees, their errors, and the subtree at a dragged penalty. */
export function PruningPath() {
  const t = useTokens()
  const { values, set } = useParams({ n: 200, noise: 0.35, seed: 1, logAlpha: -1.6 })
  const { n, noise, seed, logAlpha } = values
  const study = useMemo(() => pruningStudy({ n, noise, seed }), [n, noise, seed])

  // log10 of the path's penalties; the full tree's penalty 0 sits half a decade left of the first positive one.
  const axis = useMemo(() => {
    const first = study.alphas.length > 1 ? Math.log10(study.alphas[1]) : -2
    const lo = first - 0.5
    const logs = study.alphas.map((a, k) => (k === 0 ? lo : Math.log10(a)))
    const hi = logs[logs.length - 1] + 0.3
    const cv = study.cvAlphas.map((a, k) => (k === 0 ? (lo + (logs[1] ?? lo + 0.5)) / 2 : Math.log10(a)))
    return { lo, hi, logs, cv }
  }, [study])

  const alpha = logAlpha <= axis.lo ? 0 : 10 ** logAlpha
  const k = subtreeAt(study.alphas, alpha)
  const regions = useMemo(() => prunedRegions(study.tree, alpha, GX, GY), [study, alpha])

  const buildPath = useCallback(
    (fig: Figure) => {
      const cvLower = study.cvError.map((e, i) => Math.max(0, e - study.cvSe[i]))
      const cvUpper = study.cvError.map((e, i) => e + study.cvSe[i])
      const top = Math.max(0.55, ...cvUpper, ...study.impurities) * 1.05
      return cartesian(
        [
          band([
            {
              name: 'cross-validated ± 1 se',
              x: axis.cv,
              lower: cvLower,
              upper: cvUpper,
              colour: t.tab2,
              opacity: 0.2,
            },
          ]),
          lines([
            {
              name: '$R(T)$: total leaf Gini',
              ...steps(axis.logs, study.impurities, axis.hi),
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
            { name: 'training error', ...steps(axis.logs, study.trainError, axis.hi), colour: t.tab0, width: 2 },
            { name: 'test error', ...steps(axis.logs, study.testError, axis.hi), colour: t.tab1, width: 2 },
            { name: 'cross-validated error', x: axis.cv, y: study.cvError, colour: t.tab2, width: 2 },
          ]),
          points([
            {
              name: 'one-standard-error choice',
              x: [axis.cv[study.oneSe]],
              y: [study.cvError[study.oneSe]],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ penalty $\\alpha$ (left edge: $\\alpha = 0$)', limits: [axis.lo, axis.hi] },
          y: { label: 'error rate or impurity', limits: [0, top] },
        },
      )
    },
    [study, axis, t],
  )

  const classes = useMemo(
    () =>
      [0, 1].map((c) => {
        const idx = study.train.y.flatMap((y, i) => (y === c ? [i] : []))
        return { x: idx.map((i) => study.train.x[i][0]), y: idx.map((i) => study.train.x[i][1]) }
      }),
    [study],
  )
  const surface = useMemo(
    () =>
      heatmap(regions.z, {
        x: GX,
        y: GY,
        smooth: 'cells',
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        range: [-1.5, 2.5],
        label: 'predicted class',
      }),
    [regions, t.mode],
  )
  const buildRegions = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            { name: 'class 0', ...classes[0], colour: t.tab0, size: 5 },
            { name: 'class 1', ...classes[1], colour: t.tab1, size: 5 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [GX[0], GX[GX.length - 1]] },
          y: { label: '$x_2$', limits: [GY[0], GY[GY.length - 1]] },
        },
      ),
    [surface, classes, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Weakest-link pruning on two moons"
      caption={`A classification tree is grown by omai's CART until every leaf is pure, on ${n} two-moons points with noise of standard deviation ${formatNumber(noise)}. omai's costComplexityPath returns the penalties $\\alpha$ at which weakest links are cut; each subtree of the path is optimal on an interval of $\\alpha$, so every curve on the left is a step function. The cost $R(T)$ (dashed grey) is the total leaf Gini impurity, weighted by leaf size, as in scikit-learn. Training error (blue) rises as leaves are removed. Test error on 2000 fresh points (orange) falls at first, as the leaves that fitted label noise go, then rises once real structure is cut. Five-fold cross-validation (green, with a band of ± 1 standard error) estimates the test curve from the training data alone; the ink diamond is the largest $\\alpha$ within one standard error of its minimum. Drag the vertical line to set $\\alpha$; the right panel shows the regions of the subtree omai's pruneTree returns at that $\\alpha$, with class 0 in blue and class 1 in orange.`}
      controls={
        <>
          <NumberField
            label="training points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={600}
            integer
            ladder={[100, 200, 400]}
          />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={0.6}
            step={0.05}
            ladder={[0.1, 0.25, 0.4]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} integer />
        </>
      }
      readouts={[
        { label: 'α at the line', value: alpha === 0 ? '0' : formatNumber(alpha, { digits: 3 }) },
        { label: 'leaves', value: String(regions.leaves) },
        { label: 'training error', value: formatNumber(study.trainError[k]) },
        { label: 'test error', value: formatNumber(study.testError[k]) },
        { label: 'cross-validated error', value: `${formatNumber(study.cvError[k])} ± ${formatNumber(study.cvSe[k])}` },
        {
          label: 'one-standard-error choice',
          value: `α = ${formatNumber(study.cvAlphas[study.oneSe], { digits: 3 })}, ${study.leaves[study.oneSe]} leaves`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 320}
          narrowAspect={1.2}
          build={buildPath}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={logAlpha}
              onChange={(v) => set({ logAlpha: v })}
              min={axis.lo}
              max={axis.hi}
              step={0.01}
              label="$\log_{10}$ penalty $\alpha$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildRegions} />
      </div>
    </FigureFrame>
  )
}
