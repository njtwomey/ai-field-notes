import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import {
  LAYERS,
  type Measure,
  MEASURES,
  similarity,
  type SimilarityInput,
  type SimilarityResult,
  type Transform,
  transform,
} from '../_shared/similarity'

const INDEX = LAYERS.map((_, i) => i)
const LAST = LAYERS.length - 1
const KEEP_CELL = chain(onGrid(1), inBox([0, LAST], [0, LAST]))
const layerTick = (v: number) => (Number.isInteger(v) ? (LAYERS[v] ?? '') : '')
const measureTick = (v: number) => (Number.isInteger(v) ? (MEASURES[v]?.label ?? '') : '')

const TRANSFORMS: { value: Transform; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'rotate', label: 'random rotation' },
  { value: 'scale', label: 'isotropic scaling by 3' },
  { value: 'stretch', label: 'stretch one unit by 8' },
  { value: 'linear', label: 'random invertible linear map' },
  { value: 'shift', label: 'shift every unit by 5' },
]
const SECOND: { value: SimilarityInput['second']; label: string }[] = [
  { value: 'trained', label: 'trained, another initialisation' },
  { value: 'untrained', label: 'untrained' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Two tanh networks trained on the same two-moons points from different initialisations. Left: one similarity index
 * between every layer of network A (rows) and of network B (columns). Right: all five indices for the chosen pair,
 * before and after a transformation of network B's layer.
 */
export function LayerSimilarity() {
  const t = useTokens()
  const { values, set } = useParams({
    measure: 'linearCka' as Measure,
    change: 'stretch' as Transform,
    second: 'trained' as SimilarityInput['second'],
    epochs: 300,
    seed: 1,
    row: 3,
    col: 3,
  })
  const { measure, change, second, epochs, seed, row, col } = values
  const input = useMemo<SimilarityInput>(() => ({ second, epochs, seed }), [second, epochs, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, SimilarityResult>({
        name: 'training both networks',
        module: 'evaluating-representations/_shared/similarity',
        fn: 'similarityStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SimilarityResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, undefined)
  const stale = job.phase === 'running'

  const before = useMemo(
    () => (result ? MEASURES.map(({ value }) => result.matrices[value][row][col]) : []),
    [result, row, col],
  )
  const after = useMemo(() => {
    if (!result) return []
    if (change === 'none') return before
    const moved = transform(result.b[col], change, seed)
    return MEASURES.map(({ value }) => similarity(value, result.a[row], moved))
  }, [result, row, col, change, seed, before])

  const label = MEASURES.find((m) => m.value === measure)?.label ?? ''
  const surface = useMemo(() => {
    if (!result) return []
    const z = result.matrices[measure]
    const cells = INDEX.flatMap((i) => INDEX.map((j) => ({ x: j, y: i, v: z[i][j] })))
    const text = (dark: boolean) => {
      const subset = cells.filter((c) => c.v >= 0.6 === dark)
      return subset.length === 0
        ? []
        : [
            {
              x: subset.map((c) => c.x),
              y: subset.map((c) => c.y),
              labels: subset.map((c) => c.v.toFixed(2)),
              labelPosition: 'inside' as const,
              labelColour: dark ? '#ffffff' : '#0b0b0b',
              symbol: 'none',
            },
          ]
    }
    return [
      heatmap(z, { x: INDEX, y: INDEX, smooth: 'cells', ramp: palette.sequential, range: [0, 1], label }),
      points([...text(true), ...text(false)]),
    ]
  }, [result, measure, label])

  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(surface, {
        figure: fig,
        legend: false,
        x: { label: 'layer of network B', limits: [-0.5, LAST + 0.5], format: layerTick, ticks: { interval: 1 } },
        y: { label: 'layer of network A', limits: [-0.5, LAST + 0.5], format: layerTick, ticks: { interval: 1 } },
      }),
    [surface],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const k = MEASURES.map((_, i) => i)
      const layers =
        before.length === MEASURES.length
          ? [
              histogram(
                k.map((i) => i - 0.2),
                {
                  bins: k.flatMap((i) => [i - 0.38, i - 0.02]),
                  weights: before,
                  name: 'B as trained',
                  colour: t.muted,
                },
              ),
              histogram(
                k.map((i) => i + 0.2),
                {
                  bins: k.flatMap((i) => [i + 0.02, i + 0.38]),
                  weights: after,
                  name: 'B transformed',
                  colour: t.tab0,
                  opacity: stale ? 0.4 : 1,
                },
              ),
            ]
          : []
      return cartesian(layers, {
        figure: fig,
        x: {
          label: 'similarity index',
          limits: [-0.5, MEASURES.length - 0.5],
          format: measureTick,
          ticks: { interval: 1 },
        },
        y: { label: `similarity, ${LAYERS[row]} of A against ${LAYERS[col]} of B`, limits: [0, 1.05] },
      })
    },
    [after, before, col, row, stale, t],
  )

  const m = MEASURES.findIndex((x) => x.value === measure)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Similarity indices between the layers of two networks"
      caption={`Two networks with four tanh layers of 16 units are trained with Adam on the same 240 two-moons points; network B starts from another initialisation or is left untrained. Each layer is a 240 × 16 activation matrix (240 × 2 for the input and the logits). Left: the chosen index between layer $i$ of network A (rows, input at the bottom) and layer $j$ of network B (columns). Linear CKA, RBF CKA and Procrustes split the layers into an early block that still resembles the input and a late block that resembles the logits. At the defaults, mean CCA gives the input a similarity of 0.91 to 1.00 with every tanh layer, because a linear map of each recovers the two input coordinates almost exactly, and rates the two logit layers at 0.53, because it weights their low-variance direction as much as the class direction. Drag the orange handle to pick a pair of layers. Right: all five indices for the pair, with network B's layer as trained (grey) and after the chosen transformation (blue). Rotation, isotropic scaling and a shift change none of them; stretching one unit changes every index except mean CCA, and a random invertible linear map leaves only mean CCA exactly unchanged.${
        stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Select label="left panel" value={measure} options={MEASURES} onChange={(v) => set({ measure: v })} />
          <Select
            width="auto"
            label="transform B's layer"
            value={change}
            options={TRANSFORMS}
            onChange={(v) => set({ change: v })}
          />
          <Choice label="network B" value={second} options={SECOND} onChange={(v) => set({ second: v })} width="auto" />
          <NumberField
            label="training epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'pair', value: `${LAYERS[row]} of A, ${LAYERS[col]} of B` },
        { label: `${label}, as trained`, value: before.length ? formatNumber(before[m]) : '—' },
        { label: `${label}, transformed`, value: after.length ? formatNumber(after[m]) : '—' },
        {
          label: 'training accuracy of A and B',
          value: result ? `${formatNumber(result.accuracy[0])}, ${formatNumber(result.accuracy[1])}` : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildMatrix}
          overlay={
            <DraggablePoints
              points={[[col, row]]}
              constrain={KEEP_CELL}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ col: Math.round(p[0]), row: Math.round(p[1]) })
              }}
              colour={t.tab1}
              labels={['pair of layers']}
            />
          }
        />
        <ResponsiveChart square build={buildBars} />
      </div>
    </FigureFrame>
  )
}
