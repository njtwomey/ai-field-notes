import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { DimensionStudy, DimensionStudyInput, ManifoldId } from '../_shared/intrinsic-dimension.stage'

const MANIFOLDS = [
  { value: 'swiss-roll' as ManifoldId, label: 'Swiss roll in 3-D' },
  { value: 'sheet' as ManifoldId, label: 'curved sheet in 20-D' },
]

function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Estimating the intrinsic dimension of points on a manifold: a view of the sample, the TwoNN fit, and the
 * maximum-likelihood estimate as a function of the neighbourhood size k, against the true dimension and the number of
 * principal components that 95% of the variance needs.
 */
export function IntrinsicDimension() {
  const t = useTokens()
  const { values, set } = useParams({ manifold: 'swiss-roll' as ManifoldId, d: 3, noise: 0, n: 1000, k: 10 })
  const { manifold, d, noise, n, k } = values

  const stages = useMemo(() => {
    const input: DimensionStudyInput = { manifold, n, d, noise, seed: 1 }
    return [
      contentStage<undefined, DimensionStudy>({
        name: 'finding neighbours and estimating the dimension',
        module: 'foundations-of-representation-learning/_shared/intrinsic-dimension',
        fn: 'dimensionStudy',
        input: () => input,
      }),
    ]
  }, [manifold, n, d, noise])
  const job = useJob<DimensionStudy>({ stages, inputs: [manifold, n, d, noise] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const mleAtK = result?.mle[k - 3]
  const yTop = result ? Math.max(...result.mle, result.twoNn, result.intrinsic, result.pcaCount) * 1.15 : 4

  const buildView = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              points([
                {
                  name: 'points, coloured by the first intrinsic coordinate',
                  x: result.view[0],
                  y: result.view[1],
                  values: result.t,
                  size: 4,
                  opacity: stale ? 0.4 : 0.9,
                  outline: false,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'principal component 1' },
          y: { label: 'principal component 2' },
          aspect: 'equal',
        },
      ),
    [result, stale],
  )

  const buildTwoNn = useCallback(
    (fig: Figure) => {
      if (!result)
        return cartesian([], { figure: fig, x: { label: '$\\log(r_2 / r_1)$' }, y: { label: '$-\\log(1 - F)$' } })
      const xEnd = Math.max(...result.logRatio, 1e-6)
      const layers = [
        points([
          {
            name: 'kept ratios',
            x: result.logRatio,
            y: result.logSurvival,
            colour: t.tab0,
            size: 4,
            opacity: stale ? 0.4 : 0.8,
            outline: false,
          },
        ]),
        lines([
          {
            name: `slope $\\hat d$ = ${formatNumber(result.twoNn, { digits: 2 })}`,
            x: [0, xEnd],
            y: [0, result.twoNn * xEnd],
            colour: t.fg,
            width: 2,
          },
        ]),
      ]
      if (result.droppedLogRatio.length > 0)
        layers.push(
          points([
            {
              name: 'largest 10%, not fitted',
              x: result.droppedLogRatio,
              y: result.droppedLogSurvival,
              colour: t.muted,
              size: 4,
              opacity: 0.6,
              outline: false,
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        x: { label: '$\\log(r_2 / r_1)$', limits: [0, xEnd * 1.6] },
        y: { label: '$-\\log(1 - F)$' },
      })
    },
    [result, stale, t],
  )

  const buildMle = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: 'true dimension',
                  x: [3, result.ks[result.ks.length - 1] ?? 40],
                  y: [result.intrinsic, result.intrinsic],
                  colour: t.muted,
                  dash: 'dashed',
                },
                {
                  name: 'PCA, 95% of variance',
                  x: [3, result.ks[result.ks.length - 1] ?? 40],
                  y: [result.pcaCount, result.pcaCount],
                  colour: t.tab3,
                  dash: 'dotted',
                },
                {
                  name: 'TwoNN',
                  x: [3, result.ks[result.ks.length - 1] ?? 40],
                  y: [result.twoNn, result.twoNn],
                  colour: t.fg,
                  dash: 'dotted',
                },
                {
                  name: 'maximum likelihood at k',
                  x: result.ks,
                  y: result.mle,
                  colour: t.tab0,
                  width: 2,
                  opacity: stale ? 0.4 : 1,
                },
              ]),
              ...(mleAtK === undefined
                ? []
                : [points([{ name: `$k$ = ${k}`, x: [k], y: [mleAtK], colour: t.fg, symbol: 'diamond', size: 11 }])]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'neighbours k', limits: [3, 40] },
          y: { label: 'estimated dimension', limits: [0, yTop] },
        },
      ),
    [result, stale, mleAtK, k, yTop, t],
  )

  const sheet = manifold === 'sheet'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimating intrinsic dimension from nearest neighbours"
      caption={`${n} points on ${sheet ? `a curved ${d}-dimensional sheet in 20 dimensions, each coordinate a sine of a random linear function of the sheet's ${d} coordinates` : 'the Swiss roll, a rolled-up rectangle in three dimensions'}, with Gaussian noise of standard deviation ${formatNumber(noise)} added to every coordinate. Left: the sample on its first two principal components, coloured by the first intrinsic coordinate. Middle: the TwoNN fit. For each point the ratio of the distances to its second and first nearest neighbours, $r_2 / r_1$, is sorted and plotted against its empirical quantile $F$; on a $d$-dimensional manifold $-\\log(1 - F) = d \\log(r_2 / r_1)$, so the slope of the line through the origin estimates $d$, with the largest 10% of ratios left out of the fit. Right: the Levina–Bickel maximum-likelihood estimate from the $k$ nearest neighbours of each point, averaged over points, as $k$ grows, against the true dimension (dashed), the TwoNN estimate and the number of principal components that hold 95% of the variance. Without noise the local estimates sit near the true dimension at every $k$, while PCA counts the directions the manifold bends into. Noise fills every ambient direction at small distances, so the estimate at small $k$ rises towards the ambient dimension and falls back as $k$ reaches past the noise scale. Drag the vertical line to choose $k$.${stale ? ` (Estimating: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The estimate failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="manifold"
            value={manifold}
            options={MANIFOLDS}
            onChange={(v) => set({ manifold: v })}
            width="auto"
          />
          {sheet ? (
            <NumberField
              label="sheet dimension $d$"
              value={d}
              onChange={(v) => set({ d: v })}
              min={1}
              max={8}
              step={1}
              integer
            />
          ) : null}
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.3}
            step={0.01}
            ladder={[0, 0.02, 0.05, 0.1, 0.2]}
          />
          <NumberField
            label="points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={200}
            max={2000}
            step={50}
            integer
            ladder={[250, 500, 1000, 2000]}
          />
          <NumberField
            label="neighbours $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={3}
            max={40}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'true dimension', value: result ? String(result.intrinsic) : '…' },
        { label: 'ambient dimension', value: result ? String(result.ambient) : '…' },
        { label: 'TwoNN', value: result ? formatNumber(result.twoNn, { digits: 2 }) : '…' },
        {
          label: `maximum likelihood, k = ${k}`,
          value: mleAtK === undefined ? '…' : formatNumber(mleAtK, { digits: 2 }),
        },
        { label: 'PCA components for 95%', value: result ? String(result.pcaCount) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart square aspect={1} build={buildView} />
        <ResponsiveChart aspect={1} build={buildTwoNn} />
        <ResponsiveChart
          aspect={1}
          build={buildMle}
          overlay={
            <DraggableLine
              axis="x"
              value={k}
              onChange={(v) => set({ k: Math.round(v) })}
              min={3}
              max={40}
              step={1}
              label={`k = ${k}`}
              colour={t.tab1}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
