import { useCallback, useMemo } from 'react'
import { spearman } from 'omai-engine/stats'
import { softmax, toFlat, type Value } from 'omai-engine/tensor'
import { Generator } from 'omai-engine/random'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  classActivationMap,
  gradCamMap,
  inputGradient,
  layersBetween,
  normaliseMap,
  upsample,
} from '../_shared/explain'
import { ImageTile, type TileHandle, useTrainedCnn } from '../_shared/figure-helpers'
import { renderShapes, type ShapeItem, type ShapeName } from '../_shared/shape-texture'
import {
  asInput,
  LAYER,
  loadParams,
  paramData,
  type ParamData,
  SHAPE_CLASSES,
  shapesSetup,
  SIZE,
  smallCnn,
} from '../_shared/small-cnn'

type Method = 'cam' | 'grad-cam' | 'grad-cam++' | 'grad-cam-conv1' | 'gradient'
const METHODS: { value: Method; label: string }[] = [
  { value: 'cam', label: 'CAM (classifier weights)' },
  { value: 'grad-cam', label: 'Grad-CAM at conv2' },
  { value: 'grad-cam++', label: 'Grad-CAM++ at conv2' },
  { value: 'grad-cam-conv1', label: 'Grad-CAM at conv1' },
  { value: 'gradient', label: 'input gradient |∂y/∂x|' },
]

type Randomise = 'none' | 'linear' | 'conv2' | 'all'
const RANDOMISE: { value: Randomise; label: string; layers: number[] }[] = [
  { value: 'none', label: 'none (trained)', layers: [] },
  { value: 'linear', label: 'linear layer', layers: [LAYER.linear] },
  { value: 'conv2', label: 'linear + conv2', layers: [LAYER.linear, LAYER.conv2] },
  { value: 'all', label: 'linear + conv2 + conv1', layers: [LAYER.linear, LAYER.conv2, LAYER.conv1] },
]
const SECOND: { value: ShapeName | 'none'; label: string }[] = [
  { value: 'none', label: 'none' },
  ...SHAPE_CLASSES.map((s) => ({ value: s, label: s })),
]
const TARGETS = SHAPE_CLASSES.map((s, c) => ({ value: c, label: s }))

const RADIUS = { a: 3.5, b: 4 }
const K = SHAPE_CLASSES.length
const HALF = SIZE / 2
const clamp = (v: number, r: number) => Math.min(SIZE - r, Math.max(r, v))

/** The chosen explanation of class c as a non-negative SIZE × SIZE map scaled to a largest value of 1. */
function explain(params: ParamData, image: Float64Array, c: number, method: Method): Float64Array {
  const net = loadParams(smallCnn(K), params)
  if (method === 'gradient') return normaliseMap(inputGradient(net, image, c))
  const x = asInput(image)
  const top = layersBetween(net, LAYER.gap, LAYER.linear + 1)
  if (method === 'grad-cam-conv1')
    return normaliseMap(
      gradCamMap(layersBetween(net, 0, LAYER.pool1), layersBetween(net, LAYER.pool1, LAYER.linear + 1), x, c),
    )
  const coarse =
    method === 'cam'
      ? classActivationMap(toFlat(layersBetween(net, 0, LAYER.gap)(x)), classWeights(params, c)).map((v) =>
          Math.max(0, v),
        )
      : gradCamMap(layersBetween(net, 0, LAYER.gap), top, x, c, method === 'grad-cam++' ? 'grad-cam++' : 'grad-cam')
  return normaliseMap(upsample(coarse, HALF, HALF))
}

/** Row c of the linear layer's weight [K, 8]: the classifier weights of class c. */
const classWeights = (params: ParamData, c: number) => {
  const w = params[`${LAYER.linear}.weight`]
  const d = w.shape[1]
  return w.data.slice(c * d, (c + 1) * d)
}

/** Spearman's rank correlation of two maps, 0 when it is undefined (a constant map). */
function rankCorrelation(a: Float64Array, b: Float64Array): number {
  const rho = spearman(Array.from(a), Array.from(b)).statistic
  return Number.isFinite(rho) ? rho : 0
}

/**
 * Class activation maps of a small network trained in the page: two shapes on one input, the map for a chosen class
 * by CAM, Grad-CAM, Grad-CAM++ or the plain input gradient, and the model-randomisation sanity check.
 */
export function ClassActivationExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({
    steps: 120,
    rate: 0.02,
    first: 'disc' as ShapeName,
    second: 'cross' as ShapeName | 'none',
    target: 2,
    method: 'cam' as Method,
    randomise: 'none' as Randomise,
    ax: 4.5,
    ay: 5,
    bx: 11.5,
    by: 11,
  })
  const { steps, rate, first, second, target, method, randomise, ax, ay, bx, by } = state
  const setup = useMemo(() => shapesSetup(steps, rate), [steps, rate])
  const training = useTrainedCnn(setup)
  const trained = training.trained?.params

  /** The trained parameters with the chosen layers replaced by a fresh initialisation (seed 99). */
  const params = useMemo(() => {
    if (!trained) return null
    const layers = RANDOMISE.find((r) => r.value === randomise)?.layers ?? []
    if (!layers.length) return trained
    const fresh = paramData(smallCnn(K, 99))
    return Object.fromEntries(
      Object.entries(trained).map(([k, v]) => [k, layers.includes(Number(k.split('.')[0])) ? fresh[k] : v]),
    )
  }, [trained, randomise])

  const image = useMemo(() => {
    const items: ShapeItem[] = [{ shape: first, texture: 'solid', x: ax, y: ay, radius: RADIUS.a }]
    if (second !== 'none') items.push({ shape: second, texture: 'solid', x: bx, y: by, radius: RADIUS.b })
    return renderShapes(SIZE, items, { noise: 0.05, generator: new Generator(5) })
  }, [first, second, ax, ay, bx, by])

  const result = useMemo(() => {
    if (!params || !trained) return null
    const net = loadParams(smallCnn(K), params)
    const z = Array.from(toFlat(net.forward(asInput(image)) as Value))
    const map = explain(params, image, target, method)
    let check: { mean: number; bias: number } | null = null
    if (method === 'cam') {
      const cam = classActivationMap(
        toFlat(layersBetween(net, 0, LAYER.gap)(asInput(image))),
        classWeights(params, target),
      )
      check = {
        mean: cam.reduce((a, b) => a + b, 0) / cam.length,
        bias: params[`${LAYER.linear}.bias`].data[target],
      }
    }
    const similarity = randomise === 'none' ? null : rankCorrelation(explain(trained, image, target, method), map)
    return { z, p: Array.from(toFlat(softmax(z))), map, check, similarity }
  }, [params, trained, image, target, method, randomise])

  const handles: TileHandle[] = [
    {
      at: [ax - 0.5, ay - 0.5],
      onDrag: ([px, py]) => set({ ax: clamp(px + 0.5, RADIUS.a), ay: clamp(py + 0.5, RADIUS.a) }),
      label: 'first object',
    },
  ]
  if (second !== 'none')
    handles.push({
      at: [bx - 0.5, by - 0.5],
      onDrag: ([px, py]) => set({ bx: clamp(px + 0.5, RADIUS.b), by: clamp(py + 0.5, RADIUS.b) }),
      label: 'second object',
    })
  const contour = useMemo(() => (result ? { field: result.map, levels: [0.5] } : undefined), [result])
  const blank = useMemo(() => new Float64Array(SIZE * SIZE), [])

  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            [...SHAPE_CLASSES],
            [{ name: '$p(\\text{class} \\mid \\mathbf{x})$', values: result ? result.p : [0, 0, 0], colour: t.tab0 }],
          ),
        ],
        {
          figure: fig,
          legend: false,
          y: { label: 'p(class | x)', limits: [0, 1] },
        },
      ),
    [result, t],
  )
  const methodLabel = METHODS.find((m) => m.value === method)?.label ?? method
  const trainingLabel = training.done
    ? `${steps} steps done`
    : `step ${Math.round(training.progress * steps)} of ${steps}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the network finds each class"
      controls={
        <>
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={600}
            integer
            ladder={[60, 120, 240]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.5}
            ladder={[0.005, 0.01, 0.02, 0.05]}
          />
          <Select
            label="first object"
            value={first}
            options={SHAPE_CLASSES.map((s) => ({ value: s, label: s }))}
            onChange={(v) => set({ first: v })}
          />
          <Select label="second object" value={second} options={SECOND} onChange={(v) => set({ second: v })} />
          <Select label="class $c$" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <Select label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <Select
            label="layers re-initialised (sanity check)"
            value={randomise}
            options={RANDOMISE}
            onChange={(v) => set({ randomise: v })}
          />
        </>
      }
      caption="A network of two 3 × 3 convolutions, global average pooling and a linear layer is trained in the page on 16 × 16 images of single discs, squares and crosses. Left: an input with two objects; drag either object by its centre. The ink line is the half-maximum contour of the map. Middle: the map for class $c$, scaled to a largest value of 1; CAM and Grad-CAM at conv2 are computed on the 8 × 8 map and resampled bilinearly to 16 × 16. Right: the class probabilities. CAM and Grad-CAM at conv2 give the same map here, since the head is pooling plus a linear layer. Re-initialise layers from the top to run the model-randomisation test: a faithful map changes when the weights it describes change."
      readouts={[
        { label: 'training', value: trainingLabel },
        ...(result ? SHAPE_CLASSES.map((s, c) => ({ label: `p(${s})`, value: formatNumber(result.p[c]) })) : []),
        ...(result?.check
          ? [
              {
                label: `mean of CAM + bias = logit of ${SHAPE_CLASSES[target]}`,
                value: `${formatNumber(result.check.mean)} + ${formatNumber(result.check.bias)} = ${formatNumber(result.z[target])}`,
              },
            ]
          : []),
        ...(result && result.similarity !== null
          ? [{ label: "rank correlation with the trained network's map", value: formatNumber(result.similarity) }]
          : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[1fr_1fr_1fr]">
        <ImageTile
          values={image}
          width={SIZE}
          height={SIZE}
          range={[0, 1]}
          title="input"
          contour={contour}
          handles={handles}
          ariaLabel="Input image with draggable objects"
        />
        <ImageTile
          values={result ? result.map : blank}
          width={SIZE}
          height={SIZE}
          range={[0, 1]}
          title={`${methodLabel}, class ${SHAPE_CLASSES[target]}`}
          ariaLabel="Class activation map"
        />
        <ResponsiveChart className="min-w-0" aspect={1} label="Class probabilities" build={buildBars} />
      </div>
    </FigureFrame>
  )
}
