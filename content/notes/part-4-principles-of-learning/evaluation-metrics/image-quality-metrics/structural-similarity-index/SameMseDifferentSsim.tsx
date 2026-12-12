import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { PEAK, SIZE, distort, psnr, ssim, testImage, type Distortion, type Image } from '../_shared/image'

const REFERENCE = testImage()
const AXIS = Array.from({ length: SIZE }, (_, i) => i)
const KINDS: { value: Distortion; label: string }[] = [
  { value: 'noise', label: 'Gaussian noise' },
  { value: 'blur', label: 'blur' },
  { value: 'salt-and-pepper', label: 'salt and pepper' },
  { value: 'contrast', label: 'lower contrast' },
  { value: 'shift', label: 'brighter' },
]
const POSITIONS = KINDS.map((_, i) => i + 1)

/** Row-major image to heatmap rows, flipped so row 0 is at the top. */
const rows = (img: Float64Array | Image) =>
  AXIS.map((r) => Array.from(img.subarray((SIZE - 1 - r) * SIZE, (SIZE - r) * SIZE))).map((row) =>
    row.map((v) => (Number.isNaN(v) ? 0 : v)),
  )

const REFERENCE_ROWS = rows(REFERENCE)
const IMAGE_RANGE: [number, number] = [0, PEAK]
const SSIM_RANGE: [number, number] = [-1, 1]
const PIXELS: [number, number] = [-0.5, SIZE - 0.5]

/** One image as a square raster, row 0 at the top. */
function ImagePanel(props: { title: string; z: number[][]; range: [number, number]; diverging?: boolean }) {
  const mode = useColourMode()
  const { z, range, diverging } = props
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: AXIS,
            y: AXIS,
            smooth: 'cells',
            range,
            label: 'value',
            ...(diverging
              ? {
                  centre: 0,
                  ramp: [
                    ...palette.diverging.negative,
                    palette.diverging.midpoint[mode],
                    ...palette.diverging.positive,
                  ],
                }
              : { ramp: palette.sequential }),
          }),
        ],
        { figure: fig, aspect: 'equal', x: { limits: PIXELS }, y: { limits: PIXELS } },
      ),
    [z, range, diverging, mode],
  )
  return (
    <div className="min-w-0 space-y-1">
      <div className="text-center text-xs text-muted-foreground">{props.title}</div>
      <ResponsiveChart square build={build} />
    </div>
  )
}

/**
 * Five distortions of one image, each tuned to the same mean squared error and therefore the same PSNR. SSIM tells
 * them apart: it barely penalises a brightness or contrast change that preserves structure, and heavily penalises
 * noise, which destroys it.
 */
export function SameMseDifferentSsim() {
  const tk = useTokens()
  const { values, set } = useParams({ kind: 'noise' as Distortion, target: 225 })
  const { kind, target } = values

  const all = useMemo(
    () =>
      KINDS.map((k) => {
        const img = distort(REFERENCE, k.value, target)
        return { ...k, img, psnr: psnr(REFERENCE, img), ssim: ssim(REFERENCE, img) }
      }),
    [target],
  )
  const current = all.find((a) => a.value === kind) ?? all[0]

  const maps = useMemo(
    () => ({ distorted: rows(current.img), ssim: rows(current.ssim.map) }),
    [current.img, current.ssim.map],
  )

  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(POSITIONS, {
            bins: POSITIONS.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: all.map((a) => a.ssim.mean),
            name: 'SSIM at equal PSNR',
            colour: tk.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: 'distortion', limits: [0.5, KINDS.length + 0.5], ticks: { interval: 1 } },
          y: { label: 'mean SSIM', limits: [0, 1] },
        },
      ),
    [all, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Same PSNR, different SSIM"
      caption="Each distortion is tuned so that its mean squared error against the reference equals the target, so all five have the same PSNR. SSIM ranks them very differently: a uniform brightening or a contrast reduction keeps the image's structure and scores near 1, while noise at the same error destroys local structure and scores far lower. The right-hand map shows SSIM in each 7 × 7 window."
      controls={
        <>
          <Select label="distortion" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="target mean squared error"
            value={target}
            onChange={(v) => set({ target: v })}
            min={25}
            max={900}
            step={25}
            integer
            slider={false}
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'PSNR', value: `${formatNumber(current.psnr)} dB` },
        { label: 'SSIM', value: formatNumber(current.ssim.mean) },
      ]}
    >
      <div className="space-y-4">
        <div className="grid gap-3 md:grid-cols-3">
          <ImagePanel title="reference" z={REFERENCE_ROWS} range={IMAGE_RANGE} />
          <ImagePanel title={`distorted: ${current.label}`} z={maps.distorted} range={IMAGE_RANGE} />
          <ImagePanel title="SSIM map" z={maps.ssim} range={SSIM_RANGE} diverging />
        </div>
        <div role="img" aria-label={`SSIM for ${all.map((a) => `${a.label} ${a.ssim.mean.toFixed(2)}`).join(', ')}`}>
          <ResponsiveChart aspect={720 / 220} narrowAspect={350 / 220} build={buildBars} />
        </div>
        <p className="text-center text-xs text-muted-foreground">
          {all.map((a, i) => `${i + 1}: ${a.label} (${a.ssim.mean.toFixed(3)})`).join(' · ')}
        </p>
      </div>
    </FigureFrame>
  )
}
