import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { linearModel } from 'omai-engine/linear'
import { expit } from 'omai-engine/numerics/special'
import { Generator } from 'omai-engine/random'
import { importanceEss } from 'omai-engine/sampling'
import { item, linspace, toFlat } from 'omai-engine/tensor'

// Covariate shift in two dimensions. The labelling rule p(y = 1 | x) is the same in both domains and has a curved
// boundary, so a linear classifier is misspecified and its best line depends on where the inputs fall.
const N_SRC = 200
const N_TGT = 200
const N_TEST = 600
const SRC_MEAN: [number, number] = [-1, 0]
const SRC_SD = 0.9
const TGT_SD = 0.6
const boundary = (x1: number) => 0.35 * x1 * x1 - 0.6
const pTrue = (x1: number, x2: number) => item(expit(5 * (x2 - boundary(x1))))
const GRID = toFlat(linspace(-4, 4, 81))

const DATA = (() => {
  const r = new Generator(3)
  const pair = () => [item(r.normal([])), item(r.normal([]))] as [number, number]
  const src = Array.from({ length: N_SRC }, () => {
    const [a, b] = pair()
    return [SRC_MEAN[0] + SRC_SD * a, SRC_MEAN[1] + SRC_SD * b] as [number, number]
  })
  const y = src.map(([a, b]) => (item(r.uniform([])) < pTrue(a, b) ? 1 : 0))
  // Standard normal draws for the target; the target mean moves them, so dragging never reshuffles the sample.
  const tgt = Array.from({ length: N_TGT }, pair)
  const test = Array.from({ length: N_TEST }, pair)
  return { src, y, tgt, test }
})()

/** The labelled source points split by class, for one point set per class. */
const SOURCE_BY_CLASS = [0, 1].map((c) => {
  const idx = DATA.y.flatMap((y, i) => (y === c ? [i] : []))
  return { x: idx.map((i) => DATA.src[i][0]), y: idx.map((i) => DATA.src[i][1]) }
})

/**
 * Weighted, L2-regularised logistic regression on feature rows F whose first column is the constant 1, so the penalty
 * λ/2 |θ|² covers the intercept too; the loss is the weighted mean log loss.
 */
function logistic(F: number[][], y: number[], w: number[], lambda: number): number[] {
  const fit = linearModel({ family: 'binomial', alpha: lambda, fitIntercept: false, tol: 1e-12 }).fit({
    x: F,
    y,
    weights: w,
  })
  return [...fit.params.coef]
}

const linear = ([a, b]: [number, number]) => [1, a, b]
const quadratic = ([a, b]: [number, number]) => [1, a, b, a * a, b * b, a * b]
const dot = (u: number[], v: number[]) => u.reduce((s, x, i) => s + x * v[i], 0)

/** Expected error of a linear classifier under the true labelling rule, averaged over the given inputs. */
function expectedError(theta: number[], xs: [number, number][]) {
  let e = 0
  for (const x of xs) {
    const p = pTrue(x[0], x[1])
    e += dot(theta, linear(x)) > 0 ? 1 - p : p
  }
  return e / xs.length
}

const line = (theta: number[]) => GRID.map((x1) => -(theta[0] + theta[1] * x1) / theta[2])

const MOVE = chain(onGrid(0.05), inBox([-3, 3], [-2, 2]))

/**
 * Source and target inputs, a linear classifier trained on the labelled source, the same classifier trained with
 * importance weights from a domain classifier, and the domain classifier's estimate of the divergence.
 */
export function DomainShiftDemo({ initial = [1, 0.3] }: { initial?: [number, number] }) {
  const t = useTokens()
  const { values, set } = useParams({ mx: initial[0], my: initial[1], lambda: 1 })
  const { mx, my, lambda } = values

  const result = useMemo(() => {
    const tgt = DATA.tgt.map(([a, b]) => [mx + TGT_SD * a, my + TGT_SD * b] as [number, number])
    const test = DATA.test.map(([a, b]) => [mx + TGT_SD * a, my + TGT_SD * b] as [number, number])

    // Domain classifier on half of each sample (0 = source, 1 = target), error on the other half.
    const half = N_SRC / 2
    const trainX = [...DATA.src.slice(0, half), ...tgt.slice(0, half)]
    const trainY = [...new Array(half).fill(0), ...new Array(half).fill(1)]
    const eta = logistic(trainX.map(quadratic), trainY, new Array(2 * half).fill(1), 1e-2)
    const heldX = [...DATA.src.slice(half), ...tgt.slice(half)]
    const heldY = [...new Array(N_SRC - half).fill(0), ...new Array(N_TGT - half).fill(1)]
    const domainError = heldX.filter((x, i) => (dot(eta, quadratic(x)) > 0 ? 1 : 0) !== heldY[i]).length / heldX.length

    // With equal sample sizes, p_t(x) / p_s(x) = P(target | x) / P(source | x) = exp(logit), flattened by λ.
    const raw = DATA.src.map((x) => Math.exp(lambda * dot(eta, quadratic(x))))
    const meanW = raw.reduce((a, b) => a + b, 0) / raw.length
    const w = raw.map((v) => v / meanW)
    const ess = importanceEss(w.map((v) => Math.log(v)))

    const F = DATA.src.map(linear)
    const plain = logistic(F, DATA.y, new Array(N_SRC).fill(1), 1e-3)
    const weighted = logistic(F, DATA.y, w, 1e-3)

    return {
      tgt,
      plainLine: line(plain),
      weightedLine: line(weighted),
      sourceError: expectedError(plain, DATA.src),
      targetPlain: expectedError(plain, test),
      targetWeighted: expectedError(weighted, test),
      domainError,
      proxyA: 2 * (1 - 2 * domainError),
      ess,
    }
  }, [mx, my, lambda])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            ...SOURCE_BY_CLASS.map((s, c) => ({ name: `source, $y = ${c}$`, ...s, colour: c === 0 ? t.tab0 : t.tab1 })),
            {
              name: 'target (unlabelled)',
              x: result.tgt.map((p) => p[0]),
              y: result.tgt.map((p) => p[1]),
              colour: t.muted,
              opacity: 0.7,
            },
          ]),
          lines([
            { name: 'true boundary', x: GRID, y: GRID.map(boundary), colour: t.fg, width: 2 },
            { name: 'trained on source', x: GRID, y: result.plainLine, colour: t.tab2, width: 2 },
            { name: 'importance-weighted', x: GRID, y: result.weightedLine, colour: t.tab3, width: 2, dash: 'dashed' },
          ]),
          points([
            { x: [mx], y: [my], symbol: 'none', labels: ['target mean'], labelOffset: [8, -12], labelColour: t.fg },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-4, 4] },
          y: { label: '$x_2$', limits: [-3, 3] },
        },
      ),
    [result, mx, my, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Covariate shift, a domain classifier and importance weights"
      caption="Drag the target mean (pink handle), or use the sliders. Source points are labelled (class 0 blue, class 1 orange); target points are unlabelled (grey). The labelling rule is the same in both domains, but the true boundary (ink) is curved, so the best line for the source (green) is not the best line for the target; the importance-weighted line is dashed amber. A logistic domain classifier separates source from target inputs: its held-out error $\epsilon$ gives the proxy distance $2(1 - 2\epsilon)$, and its odds give the importance weights. Far shifts leave few effective samples and no weighting can recover."
      controls={
        <>
          <NumberField
            label="target mean, $x_1$"
            value={mx}
            onChange={(v) => set({ mx: v })}
            min={-3}
            max={3}
            step={0.05}
          />
          <NumberField
            label="target mean, $x_2$"
            value={my}
            onChange={(v) => set({ my: v })}
            min={-2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="weight exponent $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'source error', value: formatNumber(result.sourceError) },
        { label: 'target error, source fit', value: formatNumber(result.targetPlain) },
        { label: 'target error, weighted fit', value: formatNumber(result.targetWeighted) },
        { label: 'domain classifier error ε', value: formatNumber(result.domainError) },
        { label: 'proxy distance 2(1 − 2ε)', value: formatNumber(result.proxyA) },
        { label: 'effective sample size', value: `${formatNumber(result.ess)} of ${N_SRC}` },
      ]}
    >
      <div className="mx-auto w-full max-w-2xl">
        <ResponsiveChart
          aspect={4 / 3}
          narrowAspect={1}
          build={build}
          overlay={
            <DraggablePoints
              points={[[mx, my]]}
              constrain={MOVE}
              colour={t.tab4}
              labels={['target mean']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ mx: p[0], my: p[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
