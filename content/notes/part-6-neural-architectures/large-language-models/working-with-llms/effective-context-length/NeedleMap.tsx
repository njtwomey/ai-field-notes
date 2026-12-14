import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { effectiveLength, meanOverDepths, recallGrid } from '../_shared/position-bias'

/** Context lengths from 1K to 128K tokens, in half-octave steps. */
const LOG_LENGTHS = Array.from({ length: 15 }, (_, i) => 10 + i / 2)
const LENGTHS = LOG_LENGTHS.map((l) => 2 ** l)
/** Needle depths from 0 to 100 per cent of the context. */
const DEPTHS = Array.from({ length: 21 }, (_, i) => i / 20)
const DEPTH_PERCENT = DEPTHS.map((d) => 100 * d)

const tokensLabel = (l: number): string => (l >= 1024 ? `${formatNumber(l / 1024, { digits: 3 })}K` : String(l))

/**
 * Needle-in-a-haystack recall of a toy reader with a positional bias: a map over context length and needle depth, and
 * the recall averaged over depths with a draggable pass mark that defines the effective length.
 */
export function NeedleMap() {
  const t = useTokens()
  const { values, set } = useParams({ salience: 7, start: 3, end: 4, width: 0.1, threshold: 0.85 })
  const { salience, start, end, width, threshold } = values

  const grid = useMemo(
    () => recallGrid({ salience, start, end, width }, LENGTHS, DEPTHS),
    [salience, start, end, width],
  )
  const mean = useMemo(() => meanOverDepths(grid), [grid])
  const effective = effectiveLength(LENGTHS, mean, threshold)

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(grid, {
            x: LOG_LENGTHS,
            y: DEPTH_PERCENT,
            ramp: palette.sequential,
            range: [0, 1],
            label: 'recall',
            cellText: (v, row, col) =>
              `length ${tokensLabel(LENGTHS[col] ?? 0)}, depth ${formatNumber(DEPTH_PERCENT[row] ?? 0)}%: recall ${formatNumber(v, { digits: 3 })}`,
          }),
        ],
        {
          figure: fig,
          title: 'recall of the needle',
          x: { label: 'context length (tokens)', limits: [9.75, 17.25], format: (v) => tokensLabel(2 ** v) },
          y: { label: 'needle depth (% from the start)', limits: [-2.5, 102.5] },
        },
      ),
    [grid],
  )

  const buildMean = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'recall averaged over depth', x: LOG_LENGTHS, y: mean, colour: t.tab0, width: 2, markers: true },
            { name: 'recall at depth 50%', x: LOG_LENGTHS, y: grid[10] ?? [], colour: t.tab1, dash: 'dashed' },
          ]),
          ...(effective > 0
            ? [
                points([
                  {
                    name: 'effective length',
                    x: [Math.log2(effective)],
                    y: [mean[LENGTHS.indexOf(effective)] ?? 0],
                    colour: t.fg,
                    symbol: 'diamond' as const,
                    size: 12,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'recall against length',
          x: { label: 'context length (tokens)', limits: [9.75, 17.25], format: (v) => tokensLabel(2 ** v) },
          y: { label: 'recall', limits: [0, 1] },
        },
      ),
    [mean, grid, effective, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Needle in a haystack for a reader with a positional bias"
      caption="A toy reader picks one 250-token passage of the context by a softmax: the passage holding the needle scores its salience above the others, and every passage gains a bonus that decays with its distance from the start and from the end of the context, over a width given as a fraction of the context. Left: the probability of picking the needle, over context length and needle depth (0% is the start). Right: that recall averaged over depth, and at depth 50%. Drag the horizontal line to set the pass mark; the effective length (diamond) is the longest length at which the averaged recall still passes it, every shorter length passing too. Lengths double every two cells, so the number of distractor passages does too."
      controls={
        <>
          <NumberField
            label="needle salience"
            value={salience}
            onChange={(v) => set({ salience: v })}
            min={0}
            max={12}
            step={0.1}
          />
          <NumberField
            label="bonus at the start"
            value={start}
            onChange={(v) => set({ start: v })}
            min={0}
            max={8}
            step={0.1}
          />
          <NumberField
            label="bonus at the end"
            value={end}
            onChange={(v) => set({ end: v })}
            min={0}
            max={8}
            step={0.1}
          />
          <NumberField
            label="bonus width (fraction)"
            value={width}
            onChange={(v) => set({ width: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="pass mark"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.05}
            max={0.99}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'effective length', value: effective > 0 ? `${tokensLabel(effective)} tokens` : 'below 1K' },
        { label: 'recall at 128K, averaged', value: formatNumber(mean.at(-1) ?? Number.NaN, { digits: 3 }) },
        {
          label: 'recall at 128K, depth 0 / 50 / 100%',
          value: [0, 10, 20].map((r) => formatNumber(grid[r]?.at(-1) ?? Number.NaN, { digits: 2 })).join(' / '),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildMap} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildMean}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="y"
              value={threshold}
              min={0.05}
              max={0.99}
              step={0.01}
              label="pass mark"
              onChange={(v) => set({ threshold: Math.round(Math.min(0.99, Math.max(0.05, v)) * 100) / 100 })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
