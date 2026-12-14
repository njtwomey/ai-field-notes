import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points as pointLayer, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { linspace, toFlat } from 'omai-engine/tensor'
import { drawSamples, kernelRatio, logRatio, pickCentres, ratioErrors, ulsif, type Shift } from '../_shared/ratio'
import type { LsifCv, LsifCvInput } from './lsif-cv.stage'

const LO = -4
const HI = 5
const X = toFlat(linspace(LO, HI, 241))
const LOG_SIGMA = toFlat(linspace(-1, 0.5, 13))
const LOG_LAMBDA = toFlat(linspace(-3, 1, 13))
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * uLSIF's closed-form fit for a chosen kernel width σ and penalty λ, beside its cross-validated squared-loss score over
 * a grid of (σ, λ). The score needs only the two samples, so it picks both without knowing the true ratio.
 */
export function LsifSelection() {
  const t = useTokens()
  const { values, set } = useParams({ logSigma: -0.3, logLambda: -1, mean: 1, sd: 0.6, n: 200, b: 50, seed: 1 })
  const { logSigma, logLambda, mean, sd, n, b, seed } = values
  const shift: Shift = useMemo(() => ({ mean, sd }), [mean, sd])

  const data = useMemo(() => {
    const { xp, xq } = drawSamples(seed, n, n, shift)
    return { xp, xq, centres: pickCentres(xp, b) }
  }, [seed, n, shift, b])

  // The cross-validation grid takes seconds at the largest settings, so it runs in the stage worker.
  const stages = useMemo(() => {
    const input: LsifCvInput = { ...data, logSigma: LOG_SIGMA, logLambda: LOG_LAMBDA }
    return [
      contentStage<undefined, LsifCv>({
        name: 'cross-validating',
        module: 'least-squares-importance-fitting/lsif-cv',
        fn: 'lsifCv',
        input: () => input,
      }),
    ]
  }, [data])
  const job = useJob<LsifCv>({ stages, inputs: [data] })
  const cv = useLastResult<LsifCv | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const sigma = 10 ** logSigma
  const lambda = 10 ** logLambda
  const fit = useMemo(() => {
    const alpha = ulsif(data.xp, data.xq, data.centres, sigma, lambda)
    return { alpha, r: kernelRatio(alpha, data.centres, sigma, X) }
  }, [data, sigma, lambda])
  const truth = useMemo(() => X.map((x) => Math.exp(logRatio(x, shift))), [shift])
  const errors = ratioErrors(
    X,
    fit.r.map((v) => Math.log(v)),
    shift,
  )
  const zeros = fit.alpha.filter((a) => a === 0).length

  const surface = useMemo(
    () =>
      cv
        ? heatmap(cv.gap, {
            x: LOG_SIGMA,
            y: LOG_LAMBDA,
            ramp: palette.sequential,
            label: '$\\log_{10}$ excess',
            opacity: stale ? 0.4 : 1,
          })
        : null,
    [cv, stale],
  )

  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(surface ? [surface] : []),
          ...(cv
            ? [
                pointLayer([
                  {
                    name: 'lowest score',
                    x: [cv.best.logSigma],
                    y: [cv.best.logLambda],
                    colour: t.fg,
                    symbol: 'rect',
                    size: 12,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} \\sigma$', limits: [-1, 0.5] },
          y: { label: '$\\log_{10} \\lambda$', limits: [-3, 1] },
        },
      ),
    [surface, cv, t],
  )

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$r(x)$', x: X, y: truth, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'uLSIF $\\hat{r}(x)$', x: X, y: fit.r, colour: t.tab3, width: 3 },
          ]),
          rug(data.xq, { name: '$q$ sample', colour: t.tab0 }),
          rug(data.xp, { name: '$p$ sample', colour: t.tab1 }),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [LO, HI] },
          y: { label: '$r(x)$', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [truth, fit, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing $\sigma$ and $\lambda$ by cross-validation"
      caption="Left: the five-fold cross-validated score $\frac{1}{2}$ mean over held-out $q$ points of $\hat{r}^2$ $-$ mean over held-out $p$ points of $\hat{r}$, for every kernel width $\sigma$ and penalty $\lambda$. Lower is better, and it differs from the squared error $\frac{1}{2} \mathbb{E}_q[(\hat{r} - r)^2]$ by a constant, so its minimum (the square) estimates the best pair without the true ratio. The colour is $\log_{10}$ of each score's excess over the lowest, since the scores span orders of magnitude. Drag the marker to choose a pair. Right: uLSIF's fit for that pair against the true ratio (dashed). A narrow kernel with a small penalty follows individual points; a wide kernel or a large penalty flattens the fit towards a constant."
      controls={
        <>
          <NumberField
            label="mean of $p$"
            value={mean}
            onChange={(v) => set({ mean: v })}
            min={-2}
            max={3}
            step={0.05}
          />
          <NumberField
            label="standard deviation of $p$"
            value={sd}
            onChange={(v) => set({ sd: v })}
            min={0.3}
            max={1.6}
            step={0.05}
          />
          <NumberField
            label="points in each sample"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            integer
            ladder={[50, 200, 1000]}
          />
          <NumberField
            label="kernel centres $b$"
            value={b}
            onChange={(v) => set({ b: v })}
            min={5}
            max={100}
            integer
            ladder={[10, 50, 100]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: '$\\sigma$', value: formatNumber(sigma) },
        { label: '$\\lambda$', value: formatNumber(lambda) },
        {
          label: 'squared error $\\frac{1}{2} \\mathbb{E}_q[(\\hat{r} - r)^2]$',
          value: formatNumber(errors.squared),
        },
        { label: 'coefficients clipped to 0', value: `${zeros} of ${fit.alpha.length}` },
        {
          label: "cross-validation's choice",
          value: cv
            ? `σ = ${formatNumber(10 ** cv.best.logSigma)}, λ = ${formatNumber(10 ** cv.best.logLambda)}`
            : 'computing…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildScores}
          overlay={
            <DraggablePoints
              points={[[logSigma, logLambda]]}
              colour={t.tab2}
              labels={['(σ, λ)']}
              constrain={inBox([-1, 0.5], [-3, 1])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ logSigma: clamp(p[0], -1, 0.5), logLambda: clamp(p[1], -3, 1) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildFit} />
      </div>
    </FigureFrame>
  )
}
