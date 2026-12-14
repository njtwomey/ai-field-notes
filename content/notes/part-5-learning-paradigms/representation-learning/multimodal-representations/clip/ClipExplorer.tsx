import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import type { ClipCheckpoint, ClipInput } from '../_shared/tiny-clip.stage'

type TemperatureChoice = 'learned' | '0.05' | '0.2' | '1.0'
const TEMPERATURE_MODES: { value: TemperatureChoice; label: string }[] = [
  { value: 'learned', label: 'Learned temperature (initial $\\tau = 0.1$)' },
  { value: '0.05', label: 'Fixed low $\\tau = 0.05$ (sharp logits)' },
  { value: '0.2', label: 'Fixed medium $\\tau = 0.2$' },
  { value: '1.0', label: 'Fixed high $\\tau = 1.0$ (soft logits)' },
]
const MATRIX = Array.from({ length: 10 }, (_, i) => i + 0.5)
const RING = Array.from({ length: 81 }, (_, i) => (2 * Math.PI * i) / 80)
const RING_X = RING.map(Math.cos)
const RING_Y = RING.map(Math.sin)
const NONE: ClipCheckpoint[] = []

export function ClipExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ tempChoice: 'learned' as TemperatureChoice, steps: 200 })
  const { tempChoice, steps } = values

  // Synthetic image–caption pairs and a tiny CLIP, trained in the stage worker.
  const input = useMemo<ClipInput>(
    () => ({ temperature: tempChoice === 'learned' ? 'learned' : Number(tempChoice), steps }),
    [tempChoice, steps],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ClipCheckpoint[]>({
        name: 'training',
        module: 'multimodal-representations/_shared/tiny-clip',
        fn: 'tinyClip',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ClipCheckpoint[]>({ stages, inputs: [input] })
  const checkpoints = job.phase === 'done' && job.result ? job.result : NONE
  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [checkpoints, pause, seek])
  const current = checkpoints[Math.min(playback.frame, Math.max(0, checkpoints.length - 1))]

  const view = useMemo(() => {
    if (!current) return null
    const similarity = current.za.map((u) => current.zb.map((v) => u[0] * v[0] + u[1] * v[1]))
    return {
      imageX: current.za.map((p) => p[0]),
      imageY: current.za.map((p) => p[1]),
      textX: current.zb.map((p) => p[0]),
      textY: current.zb.map((p) => p[1]),
      // Lines linking each image to its caption, as one curve broken between pairs.
      linkX: current.za.flatMap((p, i) => [p[0], current.zb[i][0], NaN]),
      linkY: current.za.flatMap((p, i) => [p[1], current.zb[i][1], NaN]),
      similarity,
    }
  }, [current])

  const buildCircle = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: RING_X, y: RING_Y, colour: t.tab0, width: 1, opacity: 0.45 },
            ...(view ? [{ x: view.linkX, y: view.linkY, colour: t.tab0, width: 1 }] : []),
          ]),
          ...(view
            ? [
                points([
                  { name: 'images $f(x)$', x: view.imageX, y: view.imageY, colour: t.tab1, size: 7 },
                  { name: 'captions $g(y)$', x: view.textX, y: view.textY, colour: t.tab2, size: 8, symbol: 'cross' },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: 'Multimodal alignment circle $S^1$ (lines = paired views)',
          x: { label: 'Embedding dimension 1', limits: [-1.4, 1.4] },
          y: { label: 'Embedding dimension 2', limits: [-1.4, 1.4] },
        },
      ),
    [view, t],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              heatmap(view.similarity, {
                x: MATRIX,
                y: MATRIX,
                smooth: 'cells',
                ramp: [
                  ...palette.diverging.negative,
                  palette.diverging.midpoint[t.mode],
                  ...palette.diverging.positive,
                ],
                centre: 0,
                range: [-1, 1],
                label: '$S_{ij}$',
              }),
            ]
          : [],
        {
          figure: fig,
          title: 'Batch similarity matrix (diagonal = positive pairs)',
          x: { label: 'Text view $j$', limits: [0, 10] },
          y: { label: 'Image view $i$', limits: [0, 10] },
        },
      ),
    [view, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A CLIP dual encoder during training"
      purpose="Visualise multi-modal representation alignment on the unit circle $S^1$ and cross-modal batch similarity matrix under symmetric InfoNCE."
      caption="A small CLIP dual encoder (Radford et al., 2021) trained on synthetic image–caption pairs. Left: image embeddings $f(x)$ (orange dots) and caption embeddings $g(y)$ (green crosses) on the shared unit circle $S^1$, with a blue segment joining each image to its own caption. Right: the batch cosine similarity matrix, $S_{ij}$ the cosine of image $i$ and caption $j$. Under symmetric InfoNCE the matched pairs move together, the unmatched ones spread round the circle, and the diagonal of $S$ rises towards 1. The player opens at the first checkpoint; press play to scrub through training."
      playback={playback}
      controls={
        <>
          <Select
            label="Temperature parameter"
            value={tempChoice}
            options={TEMPERATURE_MODES}
            onChange={(v) => set({ tempChoice: v })}
          />
          <NumberField
            label="Training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1000}
            integer
            ladder={[100, 200, 400]}
          />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => (checkpoints[f] ? `step ${checkpoints[f].step}` : 'training…')}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'Step', value: current ? String(current.step) : job.phase === 'running' ? 'training…' : '—' },
        {
          label: 'Zero-shot accuracy',
          value: current ? `${formatNumber(Number((current.zeroShotSeen * 100).toFixed(1)))}%` : '—',
        },
        {
          label: 'Top-1 retrieval',
          value: current ? `${formatNumber(Number((current.retrievalTop1 * 100).toFixed(1)))}%` : '—',
        },
        { label: 'Temperature $\\tau$', value: current ? formatNumber(Number(current.temperature.toFixed(3))) : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildCircle} />
        <ResponsiveChart className="min-w-0" square build={buildMatrix} />
      </div>
    </FigureFrame>
  )
}
