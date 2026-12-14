import palette from '@design/palette.json'
import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  fillHidden,
  IMAGE_SIZE,
  type MaskStrategy,
  meanHiddenDistance,
  hiddenPatches,
  pixelMask,
  shapeImages,
  type SweepInput,
  type SweepResult,
} from '../_shared/patch-masking'

const STRATEGIES = [
  { value: 'random' as const, label: 'random' },
  { value: 'block' as const, label: 'block' },
  { value: 'grid' as const, label: 'grid' },
]
const PATCHES = [
  { value: 2, label: '2 px' },
  { value: 4, label: '4 px' },
  { value: 8, label: '8 px' },
]
const CENTRES = Array.from({ length: IMAGE_SIZE }, (_, i) => i + 0.5)
const PIXELS = { limits: [0, IMAGE_SIZE] as [number, number], show: false, splitLine: false }

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Image rows top-down to heatmap rows bottom-up. */
const flip = (rows: readonly (readonly number[])[]): number[][] => [...rows].reverse().map((r) => [...r])

/**
 * Patch masking on an image of shapes: which patches a strategy hides at a given ratio, how much of them harmonic
 * interpolation from the visible pixels recovers, and how that recovery falls as the ratio grows.
 */
export function PatchMasking() {
  const t = useTokens()
  const { values, set } = useParams({ patch: 4, ratio: 0.75, strategy: 'random' as MaskStrategy, seed: 1 })
  const { patch, ratio, strategy, seed } = values
  const grid = IMAGE_SIZE / patch
  const n = grid * grid

  const image = useMemo(() => shapeImages(1, seed)[0] ?? [], [seed])
  const hidden = useMemo(() => hiddenPatches(grid, ratio, strategy, seed * 100), [grid, ratio, strategy, seed])
  const mask = useMemo(() => pixelMask(hidden, grid, patch), [hidden, grid, patch])
  const fill = useMemo(() => fillHidden(image, mask), [image, mask])
  const distance = useMemo(() => meanHiddenDistance(mask), [mask])
  const hiddenCount = hidden.filter(Boolean).length
  const visibleShare = 1 - hiddenCount / n
  const relative = fill.baseline > 0 ? fill.rmse / fill.baseline : 0

  const stages = useMemo(
    () => [
      contentStage<undefined, SweepResult>({
        name: 'interpolating at every ratio',
        module: 'self-supervision/_shared/patch-masking',
        fn: 'patchMaskSweep',
        input: (): SweepInput => ({ patch, seed }),
      }),
    ],
    [patch, seed],
  )
  const job = useJob<SweepResult>({ stages, inputs: [patch, seed] })
  const sweep = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = sweep === undefined || sweep.input.patch !== patch || sweep.input.seed !== seed

  const masked = useMemo(
    () => flip(image.map((row, y) => row.map((v, x) => (mask[y]?.[x] ? Number.NaN : v)))),
    [image, mask],
  )
  const filled = useMemo(() => flip(fill.filled), [fill])
  const gridLines = useMemo(() => {
    const at = Array.from({ length: grid + 1 }, (_, k) => k * patch)
    return lines([
      ...at.map((v) => ({ x: [v, v], y: [0, IMAGE_SIZE], colour: t.muted, width: 0.5 })),
      ...at.map((v) => ({ x: [0, IMAGE_SIZE], y: [v, v], colour: t.muted, width: 0.5 })),
    ])
  }, [grid, patch, t])

  const buildMasked = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(masked, {
            x: CENTRES,
            y: CENTRES,
            ramp: palette.sequential,
            range: [0, 1],
            smooth: 'cells',
            colourBar: false,
            label: 'intensity',
          }),
          gridLines,
        ],
        { figure: fig, title: 'encoder input: visible patches', aspect: 'equal', legend: false, x: PIXELS, y: PIXELS },
      ),
    [masked, gridLines],
  )

  const buildFilled = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(filled, {
            x: CENTRES,
            y: CENTRES,
            ramp: palette.sequential,
            range: [0, 1],
            smooth: 'cells',
            colourBar: false,
            label: 'intensity',
          }),
          gridLines,
        ],
        {
          figure: fig,
          title: 'hidden patches filled by interpolation',
          aspect: 'equal',
          legend: false,
          x: PIXELS,
          y: PIXELS,
        },
      ),
    [filled, gridLines],
  )

  const buildSweep = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const colours: Record<MaskStrategy, string> = { random: t.tab0, block: t.tab1, grid: t.tab2 }
      return cartesian(
        [
          lines(
            sweep
              ? (['random', 'block', 'grid'] as const).map((s) => ({
                  name: s,
                  x: sweep.ratios,
                  y: sweep.error[s],
                  colour: colours[s],
                  width: s === strategy ? 2.5 : 1.5,
                  opacity,
                  markers: true,
                }))
              : [],
          ),
          points([
            {
              name: 'this image and mask',
              x: [1 - visibleShare],
              y: [relative],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'interpolation error against mask ratio',
          x: { label: 'mask ratio $r$', limits: [0, 1] },
          y: { label: 'relative error of the fill', limits: [0, 1.2] },
        },
      )
    },
    [sweep, stale, strategy, visibleShare, relative, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Masking patches: what interpolation can and cannot fill in"
      caption={`A ${IMAGE_SIZE} by ${IMAGE_SIZE} image of three shapes is cut into square patches, and a mask hides a fraction $r$ of them: at random, in rectangular blocks, or on a regular grid. Left: the visible patches, which are all that the encoder of a masked autoencoder sees. Middle: the hidden pixels filled by harmonic interpolation from the visible ones, a fill that knows nothing about shapes. Right: the error of that fill on the hidden pixels, relative to filling them with the mean visible intensity (0 is a perfect fill, 1 no better than the mean), averaged over eight images for each strategy; the diamond is the image on the left. Drag the vertical line on the right to change the mask ratio. The error grows with the ratio. At low ratios interpolation recovers much of what is hidden, so the task can be solved without recognising the shapes. At the same ratio, block masking leaves larger holes than random masking, with a larger mean distance from a hidden pixel to the nearest visible one, and is harder to interpolate; grid masking leaves small regular holes and is easier.`}
      controls={
        <>
          <Choice label="strategy" value={strategy} options={STRATEGIES} onChange={(v) => set({ strategy: v })} />
          <Choice label="patch side" value={patch} options={PATCHES} onChange={(v) => set({ patch: v })} />
          <NumberField
            label="mask ratio $r$"
            value={ratio}
            onChange={(v) => set({ ratio: v })}
            min={0.05}
            max={0.95}
            step={0.05}
            ladder={[0.15, 0.4, 0.6, 0.75, 0.9]}
          />
          <NumberField label="image seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'patches $N$', value: String(n) },
        { label: 'hidden, visible', value: `${hiddenCount}, ${n - hiddenCount}` },
        { label: 'encoder cost, linear layers', value: `${formatNumber(visibleShare)} ×` },
        { label: 'encoder cost, attention', value: `${formatNumber(visibleShare * visibleShare)} ×` },
        { label: 'mean distance from a hidden pixel to a visible one', value: `${formatNumber(distance)} px` },
        { label: 'relative error of the fill', value: formatNumber(relative) },
        ...(job.phase === 'running' ? [{ label: 'sweep', value: 'computing…' }] : []),
      ]}
    >
      <div className="grid gap-3 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildMasked} />
        <ResponsiveChart className="min-w-0" square build={buildFilled} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildSweep}
          overlay={
            <DraggableLine
              axis="x"
              value={ratio}
              min={0.05}
              max={0.95}
              step={0.05}
              label="mask ratio"
              colour={t.tab3}
              onChange={(v) => set({ ratio: Math.round(v * 20) / 20 })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
