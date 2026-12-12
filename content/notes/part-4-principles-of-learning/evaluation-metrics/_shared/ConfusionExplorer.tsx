import { useCallback, useMemo, useState } from 'react'
import { normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { METRIC_LABELS, expectedCounts, metricsFrom, type MetricKey } from './binormal'

const N = 1000
const X = toFlat(linspace(-4, 7, 221))

const show = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '—')

/** The top of a y axis that only grows (aifn `hold: 'union'` on an axis starting at 0). */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * Two class-conditional score densities, each scaled by its share of the population, a draggable decision threshold,
 * the resulting confusion matrix for 1,000 cases, and the chosen metrics. Scaling by prevalence makes imbalance
 * visible: at 1% the positive density is a sliver under the negative one.
 */
export function ConfusionExplorer({
  title = 'A confusion matrix from a threshold',
  caption,
  metrics,
  prevalence = 0.05,
  separation = 2,
  threshold = 1.5,
}: {
  title?: string
  caption?: string
  metrics: MetricKey[]
  prevalence?: number
  separation?: number
  threshold?: number
}) {
  const tk = useTokens()
  const { values, set } = useParams({ pi: prevalence, d: separation, t: threshold })
  const { pi, d, t } = values

  const counts = expectedCounts(t, d, pi, N)
  const m = metricsFrom(counts)
  const dens = useMemo(
    () => ({
      neg: X.map((x) => (1 - pi) * item(normalPdf(x))),
      pos: X.map((x) => pi * item(normalPdf(x - d))),
    }),
    [pi, d],
  )
  const top = useHeldTop(Math.max(...dens.neg, ...dens.pos) * 1.05)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'negatives', x: X, y: dens.neg, colour: tk.tab0, width: 2, area: true },
            { name: 'positives', x: X, y: dens.pos, colour: tk.tab1, width: 2, area: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'score', limits: [-4, 7] },
          y: { label: 'density × share', limits: [0, top] },
        },
      ),
    [dens, top, tk],
  )

  const cell = (label: string, value: number, tone: 'right' | 'wrong') => (
    <div
      className={
        'flex flex-col items-center justify-center rounded-md border px-3 py-2 ' +
        (tone === 'right' ? 'bg-muted/60' : 'bg-destructive/10')
      }
    >
      <span className="text-xs text-muted-foreground">{label}</span>
      <span className="font-mono text-lg tabular-nums">{Math.round(value)}</span>
    </div>
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={title}
      caption={
        caption ??
        'Negative scores follow N(0, 1) and positive scores N(d, 1); each density is scaled by its share of the population. Cases scoring above the threshold are predicted positive. Drag the threshold, or change the prevalence and the separation d, and watch the confusion matrix for 1,000 cases and the metrics below it.'
      }
      controls={
        <>
          <NumberField
            label="prevalence π"
            value={pi}
            onChange={(v) => set({ pi: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="separation d"
            value={d}
            onChange={(v) => set({ d: v })}
            min={0}
            max={4}
            step={0.1}
            slider={false}
          />
          <NumberField label="threshold t" value={t} onChange={(v) => set({ t: v })} min={-3} max={6} step={0.05} />
        </>
      }
      readouts={metrics.map((k) => ({ label: METRIC_LABELS[k], value: show(m[k]) }))}
    >
      <div className="grid items-center gap-4 md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <ResponsiveChart
          className="min-w-0"
          aspect={480 / 260}
          narrowAspect={350 / 260}
          narrowBelow={400}
          build={build}
          overlay={
            <DraggableLine
              axis="x"
              value={t}
              onChange={(v) => set({ t: v })}
              min={-3}
              max={6}
              step={0.05}
              label="threshold"
            />
          }
        />
        <div className="grid grid-cols-[auto_1fr_1fr] gap-1.5 text-center text-xs">
          <span />
          <span className="text-muted-foreground">predicted +</span>
          <span className="text-muted-foreground">predicted −</span>
          <span className="self-center text-muted-foreground">actual +</span>
          {cell('TP', counts.tp, 'right')}
          {cell('FN', counts.fn, 'wrong')}
          <span className="self-center text-muted-foreground">actual −</span>
          {cell('FP', counts.fp, 'wrong')}
          {cell('TN', counts.tn, 'right')}
        </div>
      </div>
    </FigureFrame>
  )
}
