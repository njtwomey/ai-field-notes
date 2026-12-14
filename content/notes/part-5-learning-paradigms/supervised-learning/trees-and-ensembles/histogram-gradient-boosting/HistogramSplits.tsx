import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  type BinsInput,
  type BinsResult,
  exactSplitScan,
  friedmanRows,
  histogramScan,
  squaredLossAtMean,
} from '../_shared/histogram'

const FEATURES = Array.from({ length: 10 }, (_, j) => ({
  value: String(j),
  label: `$x_{${j + 1}}$${j < 5 ? '' : ' (noise)'}`,
}))

const argmax = (v: readonly number[]) => v.reduce((k, x, i) => (x > v[k] ? i : k), 0)

/** Root split gains of one feature from the exact scan and from a gradient histogram, and validation error against bins. */
export function HistogramSplits() {
  const t = useTokens()
  const { values, set } = useParams({ feature: '0', bins: 16, iterations: 100 })
  const { feature, bins, iterations } = values
  const data = useMemo(() => friedmanRows(2000, 1, 0), [])
  const grads = useMemo(() => squaredLossAtMean(data.y), [data])

  const scans = useMemo(() => {
    const xs = data.x.map((r) => r[Number(feature)])
    const exact = exactSplitScan(xs, grads.g, grads.h, 0)
    const hist = histogramScan(xs, grads.g, grads.h, bins, 0)
    return { exact, hist, be: argmax(exact.gains), bh: argmax(hist.gains) }
  }, [data, grads, feature, bins])

  const input = useMemo((): BinsInput => ({ iterations, seed: 1 }), [iterations])
  const stages = useMemo(
    () => [
      contentStage<undefined, BinsResult>({
        name: 'boosting at each bin count',
        module: 'trees-and-ensembles/_shared/histogram',
        fn: 'bins',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<BinsResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<BinsResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'exact: every midpoint',
              x: scans.exact.thresholds,
              y: scans.exact.gains,
              colour: t.tab0,
              width: 1.5,
            },
          ]),
          points([
            {
              name: `histogram: ${scans.hist.thresholds.length} bin edges`,
              x: scans.hist.thresholds,
              y: scans.hist.gains,
              colour: t.tab1,
              size: 6,
            },
            {
              name: 'best split of each',
              x: [scans.exact.thresholds[scans.be], scans.hist.thresholds[scans.bh]],
              y: [scans.exact.gains[scans.be], scans.hist.gains[scans.bh]],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        { figure: fig, x: { label: 'threshold', limits: [0, 1] }, y: { label: 'root split gain' } },
      ),
    [scans, t],
  )

  const buildValid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'validation MSE', x: run?.bins ?? [], y: run?.validMse ?? [], colour: t.tab2, width: 2 },
            { name: 'noise variance', x: [2, 255], y: [1, 1], colour: t.muted, width: 1, dash: 'dashed' },
          ]),
          points([{ name: 'fits', x: run?.bins ?? [], y: run?.validMse ?? [], colour: t.tab2, size: 6 }]),
        ],
        {
          figure: fig,
          x: { label: 'bins per feature', scale: 'log', limits: [2, 256] },
          y: { label: 'validation mean squared error', limits: [0, 8] },
        },
      ),
    [run, t],
  )

  const status = job.phase === 'running' ? ` (boosting… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Split search on histograms"
      caption={`Friedman's first regression problem: 2000 rows, ten uniform features of which the first five enter the target, noise sd 1. Left: the gain of the first split of the first tree, $\\tfrac12(G_L^2/H_L + G_R^2/H_R - G^2/H)$ for the squared loss at the mean, at every one of 1999 midpoints (blue line) and at the edges of a ${bins}-bin histogram from omai's binFeatures (orange points), with the best split of each as an ink diamond. The bins sit at quantiles, so they are dense where the rows are, and the best histogram split is within a few per cent of the best exact split on the informative features. Right: omai's histogram gradient boosting (${iterations} iterations, 31 leaves, learning rate 0.1) trained on 600 rows with each bin count and scored on 2000 fresh rows (green), against the noise variance (dashed grey). Below about 16 bins the trees cannot place splits finely enough; above it the error is flat, while the cost of a split scan grows with the number of bins.${status}`}
      controls={
        <>
          <Select label="feature" value={feature} options={FEATURES} onChange={(v) => set({ feature: v })} />
          <NumberField
            label="bins"
            value={bins}
            onChange={(v) => set({ bins: v })}
            min={2}
            max={255}
            step={1}
            integer
            ladder={[4, 16, 64, 255]}
          />
          <NumberField
            label="boosting iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[50, 100, 200]}
          />
        </>
      }
      readouts={[
        {
          label: 'thresholds scanned',
          value: `${scans.exact.thresholds.length} exact, ${scans.hist.thresholds.length} binned`,
        },
        {
          label: 'best gain, binned / exact',
          value: formatNumber(scans.hist.gains[scans.bh] / scans.exact.gains[scans.be]),
        },
        {
          label: 'best threshold',
          value: `${formatNumber(scans.exact.thresholds[scans.be])} exact, ${formatNumber(scans.hist.thresholds[scans.bh])} binned`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildGain} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildValid} />
      </div>
    </FigureFrame>
  )
}
