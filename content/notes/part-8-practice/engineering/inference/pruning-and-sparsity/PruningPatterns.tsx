import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  BATCH_SIZE,
  METHOD_LABELS,
  METHODS,
  maskSparsity,
  NM_PATTERNS,
  nmMasks,
  pruneMasks,
  structuredUnits,
  type LayerMask,
  type PruneMethod,
  type PruningInput,
  type PruningStudy,
} from '../_shared/pruning-study'

type Show = 'one-shot' | 'fine-tuned' | 'both'
type Pattern = PruneMethod | '2:4' | '1:4'

const SHOWS = [
  { value: 'one-shot', label: 'pruned only' },
  { value: 'fine-tuned', label: 'after fine-tuning' },
  { value: 'both', label: 'both' },
]
const PATTERNS = [
  ...METHODS.map((m) => ({ value: m, label: METHOD_LABELS[m] })),
  ...NM_PATTERNS.map((p) => ({ value: p.name, label: `${p.name} semi-structured` })),
]
const percent = (v: number) => `${formatNumber(100 * v, { digits: 3 })}%`

/** A trained network on the 8 × 8 digits pruned four ways and by two N:M patterns, before and after fine-tuning. */
export function PruningPatterns() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({
    width: 48,
    epochs: 30,
    fineTuneEpochs: 3,
    learningRate: 0.01,
    fineTuneRate: 0.005,
    seed: 1,
    target: 0.7,
    show: 'one-shot' as Show,
    pattern: 'global' as Pattern,
  })
  const input = useMemo(
    (): PruningInput => ({
      width: values.width,
      epochs: values.epochs,
      fineTuneEpochs: values.fineTuneEpochs,
      learningRate: values.learningRate,
      fineTuneRate: values.fineTuneRate,
      seed: values.seed,
    }),
    [values.width, values.epochs, values.fineTuneEpochs, values.learningRate, values.fineTuneRate, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, PruningStudy>({
        name: 'training and pruning',
        module: 'inference/_shared/pruning-study',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<PruningStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<PruningStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const status =
    job.phase === 'running'
      ? `training and pruning… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'done'

  const colours: Record<PruneMethod, string> = useMemo(
    () => ({ global: t.tab0, layerwise: t.tab1, structured: t.tab2, random: t.tab3 }),
    [t],
  )
  const nm = NM_PATTERNS.find((p) => p.name === values.pattern)
  const masks = useMemo((): LayerMask[] | undefined => {
    if (!result) return undefined
    return nm
      ? nmMasks(result.layers, nm.n, nm.m)
      : pruneMasks(result.layers, values.pattern as PruneMethod, values.target, values.seed)
  }, [result, nm, values.pattern, values.target, values.seed])

  const buildCurves = useCallback(
    (fig: Figure) => {
      const x = { label: 'fraction of weights removed', limits: [0, 1] as [number, number], format: 'percent' as const }
      const y = { label: 'test accuracy', limits: [0, 1] as [number, number] }
      if (!result) return cartesian([], { figure: fig, x, y })
      const oneShot = values.show !== 'fine-tuned'
      const tuned = values.show !== 'one-shot'
      const series = [
        { name: 'chance', x: [0, 1], y: [0.1, 0.1], colour: t.muted, dash: 'dashed' as const },
        {
          name: 'dense network',
          x: [0, 1],
          y: [result.denseAccuracy, result.denseAccuracy],
          colour: t.fg,
          dash: 'dotted' as const,
        },
        ...(oneShot
          ? METHODS.map((m) => ({
              name: `${METHOD_LABELS[m]}${tuned ? ', pruned only' : ''}`,
              x: result.oneShot[m].sparsity,
              y: result.oneShot[m].accuracy,
              colour: colours[m],
            }))
          : []),
        ...(tuned
          ? METHODS.map((m) => ({
              name: `${METHOD_LABELS[m]}${oneShot ? ', fine-tuned' : ''}`,
              x: result.fineTuned[m].sparsity,
              y: result.fineTuned[m].accuracy,
              colour: colours[m],
              markers: true,
              ...(oneShot ? { dash: 'dashed' as const } : {}),
            }))
          : []),
      ]
      const nmX = result.nm.map((p) => p.sparsity)
      const nmSets = [
        ...(oneShot
          ? [
              {
                name: 'N:M, pruned only',
                x: nmX,
                y: result.nm.map((p) => p.oneShot),
                colour: t.fg,
                symbol: 'diamond',
                size: 9,
                ...(tuned ? { opacity: 0.45 } : {}),
              },
            ]
          : []),
        ...(tuned
          ? [
              {
                name: 'N:M, fine-tuned',
                x: nmX,
                y: result.nm.map((p) => p.fineTuned),
                colour: t.fg,
                symbol: 'diamond',
                size: 9,
              },
            ]
          : []),
      ]
      const labelY = result.nm.map((p) => (tuned ? p.fineTuned : p.oneShot))
      return cartesian(
        [
          lines(series),
          ...(nmX.length > 0
            ? [
                points(nmSets),
                points([
                  {
                    name: 'N:M pattern',
                    x: nmX,
                    y: labelY,
                    labels: result.nm.map((p) => p.name),
                    labelPosition: 'top',
                    symbol: 'none',
                    colour: t.fg,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x, y },
      )
    },
    [result, values.show, colours, t],
  )

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
  const buildMask = useCallback(
    (fig: Figure) => {
      const layer = result?.layers[1]
      const mask = masks?.[1]
      const axes = {
        x: { label: 'unit of hidden layer 1' },
        y: { label: 'unit of hidden layer 2' },
        aspect: 'equal' as const,
        title: 'hidden-to-hidden weights, pruned ones blank',
      }
      if (!layer || !mask) return cartesian([], { figure: fig, ...axes })
      let top = 0
      for (const v of layer.weight) top = Math.max(top, Math.abs(v))
      const z = Array.from({ length: layer.rows }, (_, r) =>
        Array.from({ length: layer.cols }, (_, c) => {
          const j = r * layer.cols + c
          return mask.weight[j] === 1 ? (layer.weight[j] ?? NaN) : NaN
        }),
      )
      const small = layer.rows * layer.cols <= 4096
      return cartesian(
        [
          heatmap(z, {
            x: Array.from({ length: layer.cols }, (_, c) => c + 1),
            y: Array.from({ length: layer.rows }, (_, r) => r + 1),
            smooth: 'cells',
            ramp,
            centre: 0,
            range: [-top, top],
            label: 'trained weight',
            ...(small
              ? {
                  cellText: (v: number, row: number, col: number) =>
                    Number.isNaN(v)
                      ? `unit ${col + 1} → unit ${row + 1}: pruned`
                      : `unit ${col + 1} → unit ${row + 1}: ${formatNumber(v)}`,
                }
              : {}),
          }),
        ],
        {
          figure: fig,
          ...axes,
          x: { ...axes.x, limits: [0.5, layer.cols + 0.5] },
          y: { ...axes.y, limits: [0.5, layer.rows + 0.5] },
        },
      )
    },
    [result, masks, ramp],
  )

  const kept = masks?.map((m) => 1 - maskSparsity([m]))
  const removedUnits =
    result && values.pattern === 'structured' ? structuredUnits(result.layers, values.target) : undefined
  const total = result ? result.layers.reduce((a, l) => a + l.rows * l.cols, 0) : 0

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pruning a digit classifier four ways"
      caption={`A network with two hidden layers of ${values.width} ReLU units, trained on ${result?.nTrain ?? '…'} of the $8 \\times 8$ handwritten digits by Adam in minibatches of ${BATCH_SIZE} for ${values.epochs} epochs, then pruned without retraining (lines) and, at 50%, 70%, 80% and 90%, also fine-tuned for ${values.fineTuneEpochs} epochs with the mask fixed (lines with markers, shown by choosing 'after fine-tuning' or 'both' under accuracy; dashed in 'both'). Accuracy is on the ${result?.nTest ?? '…'} held-out digits. Magnitude pruning ranks the trained weights by size, either across the whole network or within each layer; structured pruning removes whole hidden units with the smallest incoming weights; random pruning is the baseline. The ink diamonds are the N:M patterns, which keep the largest 2 (or 1) of every 4 consecutive weights in a row. Right: the hidden-to-hidden weight matrix under the chosen pattern, with pruned weights left blank. Drag the vertical line to set the sparsity of the matrix on the right.`}
      controls={
        <>
          <Choice
            label="accuracy"
            value={values.show}
            options={SHOWS}
            onChange={(v) => set({ show: v as Show })}
            width="auto"
          />
          <Select
            label="pattern on the right"
            value={values.pattern}
            options={PATTERNS}
            onChange={(v) => set({ pattern: v as Pattern })}
          />
          <NumberField
            label="hidden width (multiple of 4)"
            value={values.width}
            onChange={(v) => set({ width: Math.max(8, 4 * Math.round(v / 4)) })}
            min={8}
            max={128}
            step={4}
            integer
            ladder={[32, 48, 64]}
          />
          <NumberField
            label="training epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={300}
            integer
            ladder={[10, 30, 100]}
          />
          <NumberField
            label="fine-tuning epochs"
            value={values.fineTuneEpochs}
            onChange={(v) => set({ fineTuneEpochs: v })}
            min={0}
            max={50}
            integer
            ladder={[0, 3, 10]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField
            label="fine-tuning rate"
            value={values.fineTuneRate}
            onChange={(v) => set({ fineTuneRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.001, 0.005, 0.01]}
          />
          <NumberField
            label="sparsity on the right"
            value={values.target}
            onChange={(v) => set({ target: v })}
            min={0}
            max={0.98}
            step={0.01}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'dense test accuracy', value: result ? formatNumber(result.denseAccuracy, { digits: 3 }) : '…' },
        {
          label: 'weights removed',
          value: masks ? `${percent(maskSparsity(masks))} of ${total}` : '…',
        },
        { label: 'weights kept per layer (input side first)', value: kept ? kept.map(percent).join(', ') : '…' },
        ...(removedUnits !== undefined
          ? [{ label: 'hidden units removed per layer', value: `${removedUnits} of ${values.width}` }]
          : []),
        { label: 'status', value: status },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={1.25}
          build={buildCurves}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={values.target}
              onChange={(x) => set({ target: Math.min(0.98, Math.max(0, Math.round(100 * x) / 100)) })}
              min={0}
              max={0.98}
              step={0.01}
              label="sparsity of the matrix on the right"
            />
          }
        />
        <ResponsiveChart square build={buildMask} />
      </div>
    </FigureFrame>
  )
}
