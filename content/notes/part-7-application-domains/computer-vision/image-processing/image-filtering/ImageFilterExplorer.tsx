import { useCallback, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { IMAGE_ASPECT, imageChart, imageLayer } from '../_shared/image-chart'
import {
  SOBEL_X,
  SOBEL_Y,
  correlate,
  extent,
  gaussian1d,
  logKernel,
  mapImage,
  separable,
  testImage,
  type Border,
  type Image,
} from '../_shared/image'

type KernelName = 'box' | 'gaussian' | 'sobel-x' | 'sobel-y' | 'log' | 'sharpen'

const NOISY = testImage(0.08)
const CLEAN = testImage(0)

type Result = { out: Image; size: number; separable: boolean; signed: boolean }

function apply(img: Image, kernel: KernelName, boxSize: number, sigma: number, border: Border): Result {
  switch (kernel) {
    case 'box': {
      const k = new Array<number>(boxSize).fill(1 / boxSize)
      return { out: separable(img, k, k, border), size: boxSize, separable: true, signed: false }
    }
    case 'gaussian': {
      const g = gaussian1d(sigma)
      return { out: separable(img, g, g, border), size: g.length, separable: true, signed: false }
    }
    case 'sobel-x':
      return { out: correlate(img, SOBEL_X, border), size: 3, separable: true, signed: true }
    case 'sobel-y':
      return { out: correlate(img, SOBEL_Y, border), size: 3, separable: true, signed: true }
    case 'log': {
      const k = logKernel(sigma)
      return { out: correlate(img, k, border), size: k.length, separable: false, signed: true }
    }
    case 'sharpen': {
      // Unsharp masking: add back the detail that a Gaussian blur removes, with gain 1.5.
      const g = gaussian1d(sigma)
      const blurred = separable(img, g, g, border)
      return {
        out: mapImage(img, (v, r, c) => v + 1.5 * (v - blurred[r][c])),
        size: g.length,
        separable: true,
        signed: false,
      }
    }
  }
}

const KERNELS: { value: KernelName; label: string }[] = [
  { value: 'box', label: 'box' },
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'sobel-x', label: 'Sobel x' },
  { value: 'sobel-y', label: 'Sobel y' },
  { value: 'log', label: 'LoG' },
  { value: 'sharpen', label: 'sharpen' },
]
const BORDERS: { value: Border; label: string }[] = [
  { value: 'zero', label: 'zero' },
  { value: 'replicate', label: 'replicate' },
  { value: 'reflect', label: 'reflect' },
]

/** A 64 × 64 test image and the result of filtering it with a chosen kernel and border rule. */
export function ImageFilterExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({
    kernel: 'gaussian' as KernelName,
    border: 'zero' as Border,
    noisy: true as boolean,
    boxSize: 5,
    sigma: 1.5,
  })
  const { kernel, border, noisy, boxSize, sigma } = values
  const input = noisy ? NOISY : CLEAN

  const res = useMemo(() => apply(input, kernel, boxSize, sigma, border), [input, kernel, boxSize, sigma, border])
  const [lo, hi] = useMemo(() => extent(res.out), [res])
  const bound = Math.max(Math.abs(lo), Math.abs(hi), 1e-9)
  const k = res.size

  const inputLayer = useMemo(
    () => imageLayer(input, { range: [0, 1], label: 'intensity', mode: tk.mode }),
    [input, tk.mode],
  )
  const outputLayer = useMemo(
    () =>
      imageLayer(res.out, {
        range: res.signed ? [-bound, bound] : [Math.min(0, lo), Math.max(1, hi)],
        signed: res.signed,
        label: 'output',
        mode: tk.mode,
      }),
    [res, bound, lo, hi, tk.mode],
  )
  const left = useCallback((fig: Figure) => imageChart(fig, [inputLayer]), [inputLayer])
  const right = useCallback((fig: Figure) => imageChart(fig, [outputLayer]), [outputLayer])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Filtering an image with a kernel"
      caption="Left: the input. Right: the filtered image. Box and Gaussian kernels average and blur; the Gaussian has no ringing and is isotropic. Sobel kernels respond to horizontal and vertical intensity changes with a sign. The Laplacian of Gaussian (LoG) is zero on flat regions and changes sign across an edge. Sharpen (unsharp masking) adds back what a Gaussian blur removes. The default border rule, zero padding, darkens a frame at the image boundary; switch to replicate or reflect and the frame disappears."
      controls={
        <>
          <Select label="kernel" value={kernel} options={KERNELS} onChange={(v) => set({ kernel: v })} />
          <Choice label="border" value={border} options={BORDERS} onChange={(v) => set({ border: v })} />
          <Toggle label="add noise ($\sigma = 0.08$)" value={noisy} onChange={(v) => set({ noisy: v })} />
          {kernel === 'box' ? (
            <NumberField
              label="box size $k$"
              value={boxSize}
              onChange={(v) => set({ boxSize: v })}
              min={3}
              max={11}
              step={2}
              integer
              format={(v) => `${v} × ${v}`}
              draftText={(v) => String(v)}
            />
          ) : null}
          {kernel === 'gaussian' || kernel === 'log' || kernel === 'sharpen' ? (
            <NumberField
              label="Gaussian $\sigma$ (pixels)"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.5}
              max={3}
              step={0.1}
              format={(v) => v.toFixed(1)}
            />
          ) : null}
        </>
      }
      readouts={[
        { label: 'kernel size', value: `${k} × ${k}` },
        { label: 'multiply-adds per pixel, direct', value: String(k * k) },
        { label: 'separable', value: res.separable ? `yes: ${2 * k} per pixel` : 'no' },
        { label: 'output range', value: `${formatNumber(lo)} to ${formatNumber(hi)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={IMAGE_ASPECT} label="Input test image" build={left} />
        <ResponsiveChart className="min-w-0" aspect={IMAGE_ASPECT} label="Filtered image" build={right} />
      </div>
    </FigureFrame>
  )
}
