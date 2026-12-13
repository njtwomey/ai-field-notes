import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { causalConvolution } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { type KernelMode, ssmKernel } from '../_shared/ssm'

const L = 96
const FREQS = 160

type Disc = 'zoh' | 'bilinear'

// Test input: a square wave with seeded noise.
const U = (() => {
  const r = new Generator(7)
  return Array.from({ length: L }, (_, k) => (k % 40 < 20 ? 1 : -1) + 0.3 * item(r.normal([])))
})()
const STEPS = Array.from({ length: L }, (_, k) => k)
const THETA = Array.from({ length: FREQS }, (_, i) => (Math.PI * (i + 0.5)) / FREQS)

/**
 * A diagonal SSM with one real eigenvalue, or one complex-conjugate pair, discretised with step Δ. Its output is
 * computed twice, by the recurrence and by convolving with the kernel K, and the frequency response is |H(e^{iθ})|.
 */
function simulate(mode: KernelMode, alpha: number, omega: number, delta: number, disc: Disc) {
  const run = ssmKernel(mode, alpha, omega, delta, disc, U, THETA)
  const conv = toFlat(causalConvolution(U, run.kernel))
  const error = Math.max(...run.recurrent.map((v, k) => Math.abs(v - conv[k])))
  return { ...run, conv, error }
}

const MODES: { value: KernelMode; label: string }[] = [
  { value: 'real', label: 'real $\\lambda$' },
  { value: 'complex', label: 'complex pair' },
]
const DISCS: { value: Disc; label: string }[] = [
  { value: 'zoh', label: 'zero-order hold' },
  { value: 'bilinear', label: 'bilinear' },
]
const snap = (v: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))
/** Whole decades around the positive values, for a held log axis. */
const decades = (v: readonly number[]): Range => {
  const pos = v.filter((x) => x > 0 && Number.isFinite(x))
  if (pos.length === 0) return [0.1, 1]
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}
const PANEL = 360 / 260

export function SsmKernel() {
  const tk = useTokens()
  const { values, set } = useParams({
    mode: 'complex' as KernelMode,
    disc: 'zoh' as Disc,
    alpha: 0.5,
    omega: 2,
    logDelta: -1,
  })
  const { mode, alpha, omega, disc, logDelta } = values
  const delta = 10 ** logDelta

  const sim = useMemo(() => simulate(mode, alpha, omega, delta, disc), [mode, alpha, omega, delta, disc])
  const radius = sim.radius
  const memory = radius < 1 ? -1 / Math.log(radius) : Infinity
  const lambda: [number, number] = [-alpha, mode === 'complex' ? omega : 0]

  const kRange = useHeldRange(fitRange(sim.kernel))
  const hRange = useHeldRange(decades(sim.response))
  const yRange = useHeldRange(fitRange([...U, ...sim.recurrent]))

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'eigenvalue $\\lambda$',
              x: mode === 'complex' ? [-alpha, -alpha] : [-alpha],
              y: mode === 'complex' ? [omega, -omega] : [0],
              colour: tk.tab0,
            },
          ]),
          points([{ x: [lambda[0]], y: [lambda[1]], symbol: 'none', labels: ['$\\lambda$'], labelOffset: [8, -12] }]),
        ],
        {
          figure: fig,
          x: { label: '$\\mathrm{Re}\\,\\lambda$', limits: [-2.2, 0.2] },
          y: { label: '$\\mathrm{Im}\\,\\lambda$', limits: [-4.4, 4.4] },
        },
      ),
    [mode, alpha, omega, lambda, tk],
  )
  const buildKernel = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'kernel $K_k$', x: STEPS, y: sim.kernel, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: 'lag $k$', limits: [0, L - 1] },
        y: { label: '$K_k$', limits: kRange },
      }),
    [sim.kernel, kRange, tk],
  )
  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$|H|$', x: THETA, y: sim.response, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: 'frequency $\\theta$ (radians per step)', limits: [0, Math.PI] },
        y: { label: '$|H(e^{i\\theta})|$', scale: 'log', limits: hRange },
      }),
    [sim.response, hRange, tk],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input $u$', x: STEPS, y: U, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'recurrence', x: STEPS, y: sim.recurrent, colour: tk.tab0 },
          ]),
          points([{ name: 'convolution', x: STEPS, y: sim.conv, colour: tk.tab1, size: 5 }]),
        ],
        { figure: fig, x: { label: 'step $k$', limits: [0, L - 1] }, y: { label: '$y_k$', limits: yRange } },
      ),
    [sim.recurrent, sim.conv, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The SSM convolution kernel"
      caption="A diagonal state-space layer with one real eigenvalue $\lambda = -\alpha$, or a conjugate pair $\lambda = -\alpha \pm i\omega$, discretised with step $\Delta$. Drag $\lambda$ in the complex plane or use the sliders. The kernel $K_k = C \bar{A}^k \bar{B}$ decays at the rate $|\bar{A}|$ per step and oscillates at $\omega\Delta$ radians per step. A larger $\Delta$ shortens the memory and moves the resonance to a higher frequency. The output computed by the recurrence (line) and by convolution with $K$ (dots) agree to rounding error."
      controls={
        <>
          <Choice label="eigenvalues" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <Choice label="discretisation" value={disc} options={DISCS} onChange={(v) => set({ disc: v })} />
          <NumberField
            label="decay $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={2}
            step={0.05}
          />
          {mode === 'complex' && (
            <NumberField
              label="frequency $\omega$"
              value={omega}
              onChange={(v) => set({ omega: v })}
              min={0}
              max={4}
              step={0.05}
            />
          )}
          <NumberField
            label="step $\Delta$"
            value={delta}
            onChange={(v) => set({ logDelta: Math.min(0.5, Math.max(-2, Math.log10(v))) })}
            min={0.01}
            max={10 ** 0.5}
            log
            format={(v) => formatNumber(v)}
          />
        </>
      }
      readouts={[
        { label: '$|\\bar{A}|$ (pole radius)', value: formatNumber(radius) },
        {
          label: 'memory $-1 / \\ln|\\bar{A}|$',
          value: Number.isFinite(memory) ? `${formatNumber(memory)} steps` : '∞',
        },
        { label: 'max |recurrent − conv|', value: sim.error.toExponential(1) },
      ]}
    >
      <div className="grid gap-4 sm:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={PANEL}
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[lambda]}
              labels={['λ']}
              colour={tk.tab0}
              constrain={
                mode === 'complex' ? inBox([-2, -0.05], [-4, 4]) : chain(alongAxis('x', 0), inBox([-2, -0.05], [0, 0]))
              }
              onChange={(pts) => {
                const p = pts[0]
                if (!p) return
                set(
                  mode === 'complex'
                    ? { alpha: snap(-p[0], 0.05, 2), omega: snap(Math.abs(p[1]), 0, 4) }
                    : { alpha: snap(-p[0], 0.05, 2) },
                )
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={PANEL} build={buildKernel} />
        <ResponsiveChart className="min-w-0" aspect={PANEL} build={buildResponse} />
        <ResponsiveChart className="min-w-0" aspect={PANEL} build={buildOutput} />
      </div>
    </FigureFrame>
  )
}
