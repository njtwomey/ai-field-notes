import { useCallback, useDeferredValue, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { kCenterGreedy } from 'omai-engine/learn'
import { Generator, keyFromPath, permutation } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { CENTRES, SIZE, anomalyMap, patches, texture, type Spot } from '../_shared/patchMemory'

/** Uniform and normal draws from one seeded omai Generator, in the shape the shared helpers take. */
const rand = (seed: number) => {
  const s = new Generator(keyFromPath(0, seed))
  return { uniform: () => item(s.uniform([])), normal: () => item(s.normal([])) }
}

const PIXELS = Array.from({ length: SIZE }, (_, i) => i)
const IMAGE_RANGE: [number, number] = [-0.3, 1.7]
const MAP_RANGE: [number, number] = [0, 1.5]

/** Eight normal training images: stripes of random phase, each with one bright rivet at a random place. */
const BANK = (() => {
  const r = rand(3)
  return Array.from({ length: 8 }, () => {
    const phase = 2 * Math.PI * r.uniform()
    const rivet: Spot = [4 + Math.floor(20 * r.uniform()), 4 + Math.floor(20 * r.uniform())]
    return patches(texture(phase, rivet, null, r))
  }).flat()
})()

type Sampling = 'coreset' | 'random'
const SAMPLINGS: { value: Sampling; label: string }[] = [
  { value: 'coreset', label: 'greedy coreset' },
  { value: 'random', label: 'random subset' },
]
type Fraction = '1' | '0.3' | '0.1' | '0.03' | '0.01'
const FRACTIONS: { value: Fraction; label: string }[] = [
  { value: '1', label: '100 %' },
  { value: '0.3', label: '30 %' },
  { value: '0.1', label: '10 %' },
  { value: '0.03', label: '3 %' },
  { value: '0.01', label: '1 %' },
]

const clampSpot = ([c, r]: [number, number]): Spot => [
  Math.round(Math.min(CENTRES[CENTRES.length - 1], Math.max(CENTRES[0], c))),
  Math.round(Math.min(CENTRES[CENTRES.length - 1], Math.max(CENTRES[0], r))),
]

const PIXEL_LIMITS: [number, number] = [-0.5, SIZE - 0.5]
const MAP_LIMITS: [number, number] = [CENTRES[0] - 0.5, CENTRES[CENTRES.length - 1] + 0.5]

/** Nearest-neighbour patch scores against a memory bank, with coreset and random subsampling of the bank. */
export function PatchMemoryFigure() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    sampling: 'coreset' as Sampling,
    fraction: '0.1' as Fraction,
    withDent: true as boolean,
  })
  const [rivet, setRivet] = useState<Spot>([20, 8])
  const [dent, setDent] = useState<Spot>([10, 18])

  const memory = useMemo(() => {
    const f = Number(state.fraction)
    const k = Math.max(1, Math.round(f * BANK.length))
    if (f === 1) return BANK
    // Greedy k-centre (farthest-first) from the first patch, or the first k of a seeded random permutation.
    const idx =
      state.sampling === 'coreset'
        ? kCenterGreedy(BANK, k, { seedIndex: 0 }).indices
        : Array.from(toFlat(permutation(keyFromPath(0, 5), BANK.length))).slice(0, k)
    return idx.map((i) => BANK[i])
  }, [state.sampling, state.fraction])

  const image = useMemo(() => texture(1, rivet, state.withDent ? dent : null, rand(99)), [rivet, dent, state.withDent])
  const deferred = useDeferredValue({ image, memory })
  const map = useMemo(() => anomalyMap(deferred.image, deferred.memory), [deferred])

  const imageLayer = useMemo(() => {
    const z = PIXELS.map((row) => PIXELS.map((col) => image[row * SIZE + col]))
    return heatmap(z, {
      x: [0, SIZE - 1],
      y: [0, SIZE - 1],
      smooth: 'cells',
      ramp: palette.sequential,
      range: IMAGE_RANGE,
      label: 'intensity',
    })
  }, [image])
  const mapLayer = useMemo(
    () =>
      heatmap(map, {
        x: [CENTRES[0], CENTRES[CENTRES.length - 1]],
        y: [CENTRES[0], CENTRES[CENTRES.length - 1]],
        smooth: 'cells',
        ramp: palette.sequential,
        range: MAP_RANGE,
        label: 'patch score',
      }),
    [map],
  )

  const flat = map.flat()
  const top = Math.max(...flat)
  const at = (s: Spot) => map[CENTRES.indexOf(s[1])][CENTRES.indexOf(s[0])]
  const argmax = flat.indexOf(top)
  const peak: [number, number] = [CENTRES[argmax % CENTRES.length], CENTRES[Math.floor(argmax / CENTRES.length)]]

  const buildImage = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          imageLayer,
          points([
            {
              x: [rivet[0], ...(state.withDent ? [dent[0]] : [])],
              y: [rivet[1], ...(state.withDent ? [dent[1]] : [])],
              labels: ['rivet', ...(state.withDent ? ['dent'] : [])],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'column', limits: PIXEL_LIMITS },
          y: { label: 'row', limits: PIXEL_LIMITS },
        },
      ),
    [imageLayer, rivet, dent, state.withDent, tk],
  )
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian([mapLayer, points([{ x: [peak[0]], y: [peak[1]], colour: tk.fg, symbol: 'diamond', size: 14 }])], {
        figure: fig,
        x: { label: 'column', limits: MAP_LIMITS },
        y: { label: 'row', limits: MAP_LIMITS },
      }),
    [mapLayer, peak[0], peak[1], tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A patch memory bank, and why PatchCore subsamples it with a coreset"
      caption="Left: a 28 × 28 test image of diagonal stripes with a bright rivet, which is normal, and a dark dent, which is a defect. Drag either. Right: each 5 × 5 patch's distance to its nearest patch in a memory bank built from eight normal training images (4,608 patches), each with a rivet in a random place. The image's anomaly score is the largest patch score, marked with an ink diamond. Shrink the bank. A random subset loses most of the rare rivet patches, so at 10 % the largest patch score in the image sits beside the normal rivet instead of the dent. A greedy coreset keeps the patches farthest from those already kept, which preserves rare normal patterns and keeps the rivet low. The features here are raw pixels; PatchCore uses a pretrained network's mid-level features."
      controls={
        <>
          <Choice
            label="memory bank"
            value={state.sampling}
            options={SAMPLINGS}
            onChange={(v) => set({ sampling: v })}
          />
          <Select label="bank size" value={state.fraction} options={FRACTIONS} onChange={(v) => set({ fraction: v })} />
          <Toggle label="dent in the test image" value={state.withDent} onChange={(v) => set({ withDent: v })} />
        </>
      }
      readouts={[
        { label: 'patches in bank', value: String(memory.length) },
        { label: 'image score (max)', value: top.toFixed(2) },
        { label: 'rivet patch', value: at(rivet).toFixed(2) },
        ...(state.withDent ? [{ label: 'dent patch', value: at(dent).toFixed(2) }] : []),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 340}
          build={buildImage}
          overlay={
            <>
              <DraggablePoints
                points={[rivet]}
                labels={['rivet']}
                colour={tk.tab0}
                onChange={(p) => {
                  const q = p[0]
                  if (q) setRivet(clampSpot([q[0], q[1]]))
                }}
              />
              {state.withDent && (
                <DraggablePoints
                  points={[dent]}
                  labels={['dent']}
                  colour={tk.tab0}
                  onChange={(p) => {
                    const q = p[0]
                    if (q) setDent(clampSpot([q[0], q[1]]))
                  }}
                />
              )}
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 340} build={buildMap} />
      </div>
    </FigureFrame>
  )
}
