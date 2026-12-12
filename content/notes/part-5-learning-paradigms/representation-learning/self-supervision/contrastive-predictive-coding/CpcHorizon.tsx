import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { horizonStudy } from '../_shared/cpc-horizon'

const MAX_HORIZON = 40

/**
 * What a linear code of the past must keep to predict k steps ahead, for a signal made of a slow and a fast
 * autoregressive part: the information available, which part the code predicts, and the weights it puts on the past.
 */
export function CpcHorizon() {
  const t = useTokens()
  const { values, set } = useParams({
    slow: 0.98,
    fast: 0.7,
    fastVariance: 2,
    noiseVariance: 0.25,
    window: 16,
    horizon: 1,
  })
  const { slow, fast, fastVariance, noiseVariance, window: context, horizon } = values
  const study = useMemo(
    () => horizonStudy({ slow, fast, fastVariance, noiseVariance, window: context, maxHorizon: MAX_HORIZON }),
    [slow, fast, fastVariance, noiseVariance, context],
  )
  const i = Math.min(MAX_HORIZON, Math.max(1, horizon)) - 1
  const weights = study.weights[i] ?? []
  const lagAxis = weights.map((_, j) => j)

  const buildInformation = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'I(past; x at t + k)', x: study.horizons, y: study.information, colour: t.tab2 }]),
          points([
            {
              name: 'this horizon',
              x: [i + 1],
              y: [study.information[i] ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'information about the future',
          legend: false,
          x: { label: 'horizon k (steps)', limits: [1, MAX_HORIZON] },
          y: { label: 'mutual information (nats)', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [study, i, t],
  )

  const buildShares = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'slow part', x: study.horizons, y: study.predictsSlow, colour: t.tab0, width: 2 },
            {
              name: 'fast part',
              x: study.horizons,
              y: study.predictsSlow.map((v) => 1 - v),
              colour: t.tab1,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'which part the code predicts',
          x: { label: 'horizon k (steps)', limits: [1, MAX_HORIZON] },
          y: { label: 'share of the explained covariance', limits: [0, 1] },
        },
      ),
    [study, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        weights.length === 0
          ? []
          : [
              histogram(lagAxis, {
                bins: lagAxis.flatMap((k) => [k - 0.4, k + 0.4]),
                weights,
                name: 'weight on x at t − lag',
                colour: t.tab3,
              }),
            ],
        {
          figure: fig,
          title: `code weights at k = ${i + 1}`,
          legend: false,
          x: { label: 'lag into the past', limits: [-0.6, context - 0.4] },
          y: { label: 'weight' },
        },
      ),
    [weights, lagAxis, context, i, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The prediction horizon selects slow features"
      caption={`A signal is the sum of a slow autoregressive part (coefficient φ_s, variance 1), a fast one (coefficient φ_f) and white noise. The context is the last W values. For Gaussian signals the critic that InfoNCE learns uses the context only through the best linear prediction of the value k steps ahead, so the weights of that prediction are the code CPC needs; everything here is computed exactly from the autocovariances. Left: the mutual information between the context and the value k steps ahead. Middle: how much of what the code predicts is the slow part and how much the fast part. Right: the code's weights on the past values at the chosen horizon. Drag the vertical line in the middle panel to change the horizon. At k = 1 the code leans on the latest value and mostly predicts the fast part. As k grows the fast part becomes unpredictable, the code spreads its weight over the window to average the fast part away, and almost everything it predicts is slow.`}
      controls={
        <>
          <NumberField
            label="slow coefficient φ_s"
            value={slow}
            onChange={(v) => set({ slow: v })}
            min={0.5}
            max={0.995}
            ladder={[0.9, 0.95, 0.98, 0.99]}
            slider={false}
          />
          <NumberField
            label="fast coefficient φ_f"
            value={fast}
            onChange={(v) => set({ fast: v })}
            min={-0.9}
            max={0.9}
            ladder={[0, 0.3, 0.5, 0.7]}
            slider={false}
          />
          <NumberField
            label="fast variance"
            value={fastVariance}
            onChange={(v) => set({ fastVariance: v })}
            min={0}
            max={10}
            ladder={[0.5, 1, 2, 4]}
            slider={false}
          />
          <NumberField
            label="noise variance"
            value={noiseVariance}
            onChange={(v) => set({ noiseVariance: v })}
            min={0}
            max={4}
            ladder={[0.1, 0.25, 1]}
            slider={false}
          />
          <NumberField
            label="context length W"
            value={context}
            onChange={(v) => set({ window: v })}
            min={1}
            max={40}
            integer
            ladder={[4, 8, 16, 32]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'horizon k', value: String(i + 1) },
        { label: 'I(past; future)', value: `${formatNumber(study.information[i] ?? 0)} nats` },
        { label: 'share predicted from the slow part', value: formatNumber(study.predictsSlow[i] ?? 0) },
        { label: 'correlation of the code with the slow part now', value: formatNumber(study.slowCorrelation[i] ?? 0) },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildInformation} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.1}
          build={buildShares}
          overlay={
            <DraggableLine
              axis="x"
              value={i + 1}
              min={1}
              max={MAX_HORIZON}
              step={1}
              label="horizon k"
              colour={t.fg}
              onChange={(v) => set({ horizon: Math.round(v) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
