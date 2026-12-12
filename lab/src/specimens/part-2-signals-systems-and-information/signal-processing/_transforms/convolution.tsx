/**
 * "Convolution and the convolution theorem": convolution in time against multiplication of DFTs, with a kernel whose
 * taps are dragged; circular against linear convolution as the zero-padding grows. Convolution is omai-engine's
 * `convolve`, the transforms its `fft` and `ifft`, the bin-by-bin product `cMul`.
 */
import { convolve } from 'omai-engine/numerics/convolution'
import { fft, ifft } from 'omai-engine/numerics/fourier'
import { absComplex, cMul, real, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useCallback, useMemo, useState } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import { fmt, range, stems } from './common'

const N = 48
const L = 9

type InputKind = 'pulse' | 'step' | 'impulses' | 'chirp'
const INPUTS: { value: InputKind; label: string }[] = [
  { value: 'pulse', label: 'rectangular pulse' },
  { value: 'step', label: 'noisy step' },
  { value: 'impulses', label: 'three impulses' },
  { value: 'chirp', label: 'rising chirp' },
]

type KernelKind = 'box' | 'gauss' | 'decay' | 'diff'
const KERNELS: Record<KernelKind, { label: string; taps: number[] }> = {
  box: { label: 'moving average', taps: [0, 0, 1 / 5, 1 / 5, 1 / 5, 1 / 5, 1 / 5, 0, 0] },
  gauss: {
    label: 'Gaussian',
    taps: range(L).map((i) => Math.exp(-0.5 * ((i - 4) / 1.4) ** 2) / (1.4 * Math.sqrt(2 * Math.PI))),
  },
  decay: {
    label: 'exponential decay (causal)',
    taps: range(L).map((i) => (i >= 4 ? (0.4 * 0.6 ** (i - 4)) / (1 - 0.6 ** 5) : 0)),
  },
  diff: { label: 'difference (edge detector)', taps: [0, 0, 0, 1, 0, -1, 0, 0, 0] },
}
const KERNEL_OPTIONS = (Object.keys(KERNELS) as KernelKind[]).map((value) => ({ value, label: KERNELS[value].label }))

function input(kind: InputKind): number[] {
  return range(N).map((i) => {
    if (kind === 'pulse') return i >= 14 && i < 30 ? 1 : 0
    if (kind === 'step') return (i >= 20 ? 1 : 0) + 0.15 * Math.sin(i * 2.3) * Math.cos(i * 0.7)
    if (kind === 'impulses') return i === 8 ? 1 : i === 22 ? -0.6 : i === 30 ? 0.8 : 0
    return Math.cos(0.004 * Math.PI * i * i)
  })
}

/** The circular convolution of x and h at M points: the inverse DFT of the bin-by-bin product of their M-point DFTs. */
function viaDft(x: readonly number[], h: readonly number[], m: number) {
  const X = fft([...x], m)
  const H = fft([...h], m)
  return { X, H, y: toFlat(real(ifft(cMul(X, H)))) }
}

/** Each tap moves only up and down at its own index. */
const TAP_BOX = inBox([0, L - 1], [-1.2, 1.2])
const TAP_RULES = range(L).map((i) => chain(alongAxis('y', i), TAP_BOX))

export function ConvolutionTheoremFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ kind: 'pulse' as InputKind, kernel: 'decay' as KernelKind })
  const { kind, kernel } = values
  const [edit, setEdit] = useState<{ kernel: KernelKind; taps: number[] } | null>(null)
  const taps = edit?.kernel === kernel ? edit.taps : KERNELS[kernel].taps
  const x = useMemo(() => input(kind), [kind])
  const M = N + L - 1
  const out = useMemo(() => {
    const direct = toFlat(convolve(x, taps))
    // The theorem: the DFT of the linear convolution is the product of the DFTs, at M = N + L − 1 points.
    const { X, H, y } = viaDft(x, taps, M)
    const half = range(Math.floor(M / 2) + 1)
    const absX = toFlat(absComplex(X))
    const absH = toFlat(absComplex(H))
    return {
      direct,
      viaDft: y,
      gap: Math.max(...direct.map((v, i) => Math.abs(v - (y[i] ?? 0)))),
      f: half.map((k) => k / M),
      X: half.map((k) => absX[k] ?? 0),
      H: half.map((k) => absH[k] ?? 0),
      Y: half.map((k) => (absX[k] ?? 0) * (absH[k] ?? 0)),
    }
  }, [x, taps, M])
  const n = range(M)
  const vRange = useHeldRange(padRange(extentOf([...x, ...out.direct, ...out.viaDft]) ?? [-1, 1], 0.05), kind)
  const magRange = useHeldRange([0, (extentOf([...out.X, ...out.Y])?.[1] ?? 1) * 1.05], `${kind}${kernel}`)
  const hmagRange = useHeldRange([0, (extentOf(out.H)?.[1] ?? 1) * 1.05], kernel)
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'x', x: range(N), y: x, colour: tk.muted, width: 1, opacity: 0.7 },
            { ...stems(n, out.direct), colour: tk.tab0, width: 1 },
          ]),
          points([
            { name: 'y = x ∗ h (direct)', x: n, y: out.direct, colour: tk.tab0, size: 4 },
            { name: 'IDFT(X·H)', x: n, y: out.viaDft, colour: tk.tab1, size: 7, symbol: 'triangle' },
          ]),
        ],
        { figure: fig, x: { label: 'sample n', limits: [-1, M] }, y: { label: 'value', limits: vRange } },
      ),
    [x, out, n, M, vRange, tk],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '|X|', x: out.f, y: out.X, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: '|Y| = |X||H|', x: out.f, y: out.Y, colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles/sample)', limits: [0, 0.5] },
          y: { label: '|DFT|', limits: magRange },
        },
      ),
    [out, magRange, tk],
  )
  const buildKernel = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'h', ...stems(range(L), taps), colour: tk.tab2, width: 2 }])], {
        figure: fig,
        x: { label: 'tap', limits: [-0.5, L - 0.5], ticks: { interval: 1 } },
        y: { label: 'h[k]', limits: [-1.2, 1.2] },
      }),
    [taps, tk],
  )
  const buildKernelSpectrum = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '|H|', x: out.f, y: out.H, colour: tk.tab2 }])], {
        figure: fig,
        x: { label: 'frequency (cycles/sample)', limits: [0, 0.5] },
        y: { label: '|H|', limits: hmagRange },
      }),
    [out, hmagRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Convolution in time is multiplication in frequency"
      purpose="Sliding the flipped kernel along the input and summing products gives the same output as multiplying the two DFTs bin by bin and inverting, once both are zero-padded to the full output length."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · signals" columns={2}>
            <Select label="input x" value={kind} options={INPUTS} onChange={(v) => set({ kind: v })} />
            <Select
              label="kernel h (then drag its taps)"
              value={kernel}
              options={KERNEL_OPTIONS}
              onChange={(v) => set({ kernel: v })}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'output length N + L − 1', value: M },
        { label: 'max |direct − via DFT|', value: out.gap.toExponential(1) },
        { label: 'Σ h', value: fmt(taps.reduce((a, b) => a + b, 0)) },
      ]}
      caption="Drag any tap of h up or down (its lower-left panel): the output and the spectra update together. The output computed by omai-engine's convolve (stems) and by fft · fft → ifft (triangles) agree to rounding. On the right, |Y| = |X|·|H|: a smoothing kernel is a low-pass, the difference kernel a high-pass that zeroes DC."
    >
      <div className="grid gap-2 md:grid-cols-3">
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={480 / 240} narrowAspect={1.6} build={buildTime} />
        <ResponsiveChart className="min-w-0" aspect={240 / 240} narrowAspect={1.6} build={buildSpectrum} />
        <ResponsiveChart
          className="min-w-0 md:col-span-2"
          aspect={480 / 240}
          narrowAspect={1.6}
          build={buildKernel}
          overlay={
            <DraggablePoints
              points={taps.map((t, i): [number, number] => [i, t])}
              onChange={(pts) => setEdit({ kernel, taps: pts.map((p) => p[1]) })}
              constrainEach={(i) => TAP_RULES[i] ?? TAP_BOX}
              colour={tk.tab2}
              labels={taps.map((_, i) => `tap h[${i}]`)}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={240 / 240} narrowAspect={1.6} build={buildKernelSpectrum} />
      </div>
    </FigureFrame>
  )
}

const N0 = 24
const LEN = 10
const X_CIRC = range(N0).map((i) => (i < 16 ? 1 - i / 20 : 0.2))
const H_CIRC = range(LEN).map((i) => 0.35 * 0.75 ** i)
const LINEAR = toFlat(convolve(X_CIRC, H_CIRC))

export function CircularConvolutionFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ pad: 0 })
  const P = values.pad
  const size = N0 + P
  const circular = useMemo(() => viaDft(X_CIRC, H_CIRC, size).y, [size])
  const wrapped = Math.max(0, LEN - 1 - P)
  const err = Math.max(...circular.map((v, i) => Math.abs(v - (LINEAR[i] ?? 0))))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(wrapped > 0
            ? [
                polygons([
                  {
                    name: 'wrapped tail',
                    points: [
                      [-0.5, -0.1],
                      [wrapped - 0.5, -0.1],
                      [wrapped - 0.5, 1.6],
                      [-0.5, 1.6],
                    ],
                    colour: tk.danger,
                    opacity: 0.12,
                    edges: false,
                  },
                ]),
              ]
            : []),
          lines([
            { name: 'linear x ∗ h', x: range(LINEAR.length), y: LINEAR, colour: tk.fg },
            { ...stems(range(size), circular), colour: tk.tab0, width: 1 },
          ]),
          points([{ name: `circular, M = ${size}`, x: range(size), y: circular, colour: tk.tab0, size: 5 }]),
        ],
        { figure: fig, x: { label: 'sample n', limits: [-1, N0 + LEN] }, y: { label: 'output', limits: [-0.1, 1.6] } },
      ),
    [circular, size, wrapped, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Circular against linear convolution"
      purpose="Multiplying two M-point DFTs convolves circularly: the tail beyond M wraps onto the start. Padding both inputs to M ≥ N + L − 1 leaves no tail to wrap, and the result equals the linear convolution."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · padding" columns={1}>
            <NumberField
              label="zero-padding P (samples added to each input)"
              value={P}
              onChange={(v) => set({ pad: v })}
              min={0}
              max={12}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'DFT length M = N + P', value: `${size} (need ≥ ${N0 + LEN - 1})` },
        { label: 'samples corrupted by wrap-around', value: wrapped },
        { label: 'max |circular − linear|', value: err.toExponential(1) },
      ]}
      caption="x has N = 24 samples and h has L = 10 (a decaying exponential). Step P up: the shaded wrap-around region at the start shrinks by one sample per step, and at P = 9 (M = 33) the circular result (stems) lies on the linear one (curve) everywhere."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
