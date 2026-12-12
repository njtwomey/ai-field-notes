import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CueConflictResult } from '../_shared/cnn-runs.stage'
import { ImageTile, useTrainedCnn } from '../_shared/figure-helpers'
import {
  CUE_TEXTURES,
  cueConflictSets,
  imageAt,
  SHAPE_CLASSES,
  SIZE,
  trainingSet,
  type TrainSetup,
} from '../_shared/small-cnn'

const TEXTURE_NAMES = ['horizontal stripes', 'vertical stripes', 'checks']
/** A few cue-conflict images to show, two of each shape. */
const SHOWN = [0, 1, 50, 51, 100, 101]
const SHOWN_TRAIN = [0, 1, 40, 41, 80, 81]
const DECISIONS = ['shape class', 'texture class', 'neither']

/**
 * A small network trained on shapes whose texture matches their class, then tested on cue-conflict images with the
 * shape of one class and the texture of another. Restyling a share of the training images (drawing their texture at
 * random) removes texture as a reliable cue and moves the decisions from texture to shape.
 */
export function CueConflict() {
  const t = useTokens()
  const { values: state, set } = useParams({ restyle: 0, steps: 120, rate: 0.02 })
  const { restyle, steps, rate } = state
  const setup: TrainSetup = useMemo(
    () => ({
      shapes: SHAPE_CLASSES,
      textures: CUE_TEXTURES,
      restyle,
      perClass: 40,
      steps,
      learningRate: rate,
      batchSize: 30,
      seed: 1,
    }),
    [restyle, steps, rate],
  )
  const training = useTrainedCnn(setup)
  const trained = training.trained
  const train = useMemo(() => trainingSet(setup), [setup])
  const conflict = useMemo(() => cueConflictSets().conflict, [])

  const stages = useMemo(
    () => [
      contentStage<undefined, CueConflictResult>({
        name: 'testing on cue-conflict images',
        module: 'interpreting-convolutional-networks/_shared/cnn-runs',
        fn: 'cueConflict',
        input: () => trained?.params,
      }),
    ],
    [trained],
  )
  const job = useJob<CueConflictResult>({ stages, inputs: [stages], active: trained !== undefined })
  const scored = trained && job.phase === 'done' ? job.result : undefined

  const result = useMemo(() => {
    if (!scored) return null
    let shape = 0
    let texture = 0
    scored.pred.forEach((p, i) => {
      if (p === conflict.shape[i]) shape++
      else if (p === conflict.texture[i]) texture++
    })
    const n = scored.pred.length
    return {
      pred: scored.pred,
      shape: shape / n,
      texture: texture / n,
      other: (n - shape - texture) / n,
      bias: shape + texture > 0 ? shape / (shape + texture) : Number.NaN,
      matched: scored.matched,
      silhouettes: scored.silhouettes,
    }
  }, [scored, conflict])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(DECISIONS, [
            {
              name: 'share of decisions',
              values: result ? [result.shape, result.texture, result.other] : [0, 0, 0],
              colour: t.tab0,
            },
          ]),
        ],
        { figure: fig, legend: false, y: { label: 'share of cue-conflict decisions', limits: [0, 1] } },
      ),
    [result, t],
  )
  const trainingLabel = training.done
    ? `${steps} steps done`
    : `step ${Math.round(training.progress * steps)} of ${steps}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Shape or texture on cue-conflict images"
      controls={
        <>
          <NumberField
            label="restyled share ρ"
            value={restyle}
            onChange={(v) => set({ restyle: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.25, 0.5, 1]}
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={600}
            integer
            ladder={[60, 120, 240]}
            slider={false}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.5}
            ladder={[0.005, 0.01, 0.02, 0.05]}
            slider={false}
          />
        </>
      }
      caption="The network of the chapter (two 3 × 3 convolutions, global average pooling, a linear layer) is trained in the page on 16 × 16 shapes filled with a texture: discs with horizontal stripes, squares with vertical stripes, crosses with checks. Restyled training images (share ρ) get a texture drawn at random. Left: training images. Middle: cue-conflict test images, each with the shape of one class and the texture of another, labelled with the network's answer. Right: the decisions on 150 cue-conflict images. At ρ = 0 both cues predict the label perfectly and the network answers by texture; raise ρ and its answers move to the shape."
      readouts={[
        { label: 'training', value: trainingLabel },
        { label: 'shape bias, shape ÷ (shape + texture)', value: result ? formatNumber(result.bias) : '—' },
        { label: 'accuracy, texture matches shape', value: result ? formatNumber(result.matched) : '—' },
        { label: 'accuracy, plain silhouettes', value: result ? formatNumber(result.silhouettes) : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[1fr_1fr_1fr]">
        <div>
          <div className="mb-1 text-xs text-muted-foreground">training images</div>
          <div className="grid grid-cols-3 gap-2">
            {SHOWN_TRAIN.map((i) => (
              <ImageTile
                key={i}
                values={imageAt(train.x, i)}
                width={SIZE}
                height={SIZE}
                range={[0, 1]}
                title={SHAPE_CLASSES[train.shape[i]]}
                ariaLabel={`Training image of a ${SHAPE_CLASSES[train.shape[i]]}`}
              />
            ))}
          </div>
        </div>
        <div>
          <div className="mb-1 text-xs text-muted-foreground">cue-conflict images: shape / texture → answer</div>
          <div className="grid grid-cols-3 gap-2">
            {SHOWN.map((i) => {
              const p = result ? result.pred[i] : -1
              const verdict =
                p < 0 ? '' : p === conflict.shape[i] ? 'shape' : p === conflict.texture[i] ? 'texture' : 'other'
              return (
                <div key={i}>
                  <ImageTile
                    values={imageAt(conflict.x, i)}
                    width={SIZE}
                    height={SIZE}
                    range={[0, 1]}
                    title={p < 0 ? '' : `→ ${SHAPE_CLASSES[p]}`}
                    ariaLabel={`Cue-conflict image: ${SHAPE_CLASSES[conflict.shape[i]]} with ${TEXTURE_NAMES[conflict.texture[i]]}`}
                  />
                  <div className="text-[10px] leading-tight text-muted-foreground">
                    {SHAPE_CLASSES[conflict.shape[i]]} / {TEXTURE_NAMES[conflict.texture[i]]}
                    {verdict && ` (${verdict})`}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          label="Shares of shape, texture and other decisions"
          build={build}
        />
      </div>
    </FigureFrame>
  )
}
