import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import {
  causalConvolution,
  type LRUParams,
  lruEigenvalues,
  lruInit,
  lruScan,
  parallelScanComplex,
} from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { absComplex, complex, exp, mul, ones, tensor, toArray, toFlat, zeros } from 'omai-engine/tensor'

const T = 256
const STEPS = Array.from({ length: T }, (_, k) => k)
const CIRCLE = Array.from({ length: 181 }, (_, i) => (2 * Math.PI * i) / 180)

/** A burst of seeded noise for 32 steps, then silence, so the output shows how long the layer remembers. */
const U = (() => {
  const burst = toFlat(new Generator(5).normal([32]))
  return STEPS.map((k) => (k < 32 ? burst[k] : 0))
})()
/** The input and a unit impulse as one sequence of one channel, [1, T, 1]. */
const U_SEQUENCE = [U.map((u) => [u])]
const IMPULSE = STEPS.map((k) => (k === 0 ? 1 : 0))
const IMPULSE_SEQUENCE = [IMPULSE.map((u) => [u])]
const IMPULSE_COLUMN = tensor(IMPULSE.map((u) => [u]))

const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(4))

const ring = (radius: number) => ({
  x: CIRCLE.map((a) => radius * Math.cos(a)),
  y: CIRCLE.map((a) => radius * Math.sin(a)),
})

/**
 * The linear recurrent unit's eigenvalues, drawn uniformly on the ring r_min ≤ |λ| ≤ r_max with phases up to a
 * maximum, and what they do: impulse responses of each state, and the output on a burst of noise computed both by
 * the parallel scan and by convolution with the layer's kernel.
 */
export function LruRing() {
  const tk = useTokens()
  const { values, set } = useParams({
    rMin: 0.9,
    rMax: 0.99,
    phase: 2,
    n: 16,
    normalise: true as boolean,
    seed: 0,
  })
  const { rMin, rMax, phase, n, normalise, seed } = values
  const lo = Math.min(rMin, rMax)
  const hi = Math.max(rMin, rMax)
  const model = useMemo(() => {
    const init = lruInit(keyFromPath(0, seed, 0), n, 1, { rMin: lo, rMax: hi, maxPhase: phase * Math.PI })
    const rc = new Generator(keyFromPath(0, seed, 1))
    const scale = 1 / Math.sqrt(n)
    // One input and one output: B = 1 for every state, complex normal C, no skip; γ = 1 without the normalisation.
    const params: LRUParams = {
      ...init,
      gammaLog: normalise ? init.gammaLog : zeros([n]),
      bRe: ones([n, 1]),
      bIm: zeros([n, 1]),
      cRe: rc.normal([1, n], 0, scale),
      cIm: rc.normal([1, n], 0, scale),
      d: zeros([1]),
    }
    const eigen = lruEigenvalues(params)
    const ev = {
      re: toFlat(eigen.re),
      im: toFlat(eigen.im),
      modulus: toFlat(absComplex(complex(eigen.re, eigen.im))),
    }
    const scanY = toFlat(lruScan(params, U_SEQUENCE).y)
    // The kernel K_k is the layer's response to a unit impulse; the convolution with it gives the scan's output.
    const kernel = toFlat(lruScan(params, IMPULSE_SEQUENCE).y)
    const conv = toFlat(causalConvolution(U, kernel))
    // Impulse response of each state, Re(γ_j λ_j^k): the scan of h_k = λ h_{k−1} + γ δ_k.
    const impulse = parallelScanComplex(eigen, { re: mul(IMPULSE_COLUMN, exp(params.gammaLog)), im: zeros([T, n]) })
    const stateRows = toArray(impulse.re) as number[][]
    const responses = Array.from({ length: n }, (_, j) => stateRows.map((row) => row[j]))
    const gammaLog = toFlat(init.gammaLog)
    const halfLives = ev.modulus.map((r) => Math.log(0.5) / Math.log(r)).sort((a, b) => a - b)
    const gains = ev.modulus.map((r, j) => (normalise ? Math.exp(2 * gammaLog[j]) : 1) / (1 - r * r))
    const error = Math.max(...scanY.map((v, k) => Math.abs(v - conv[k])))
    return { ev, scan: scanY, conv, kernel, responses, halfLives, gain: gains.reduce((a, g) => a + g, 0) / n, error }
  }, [seed, n, lo, hi, phase, normalise])

  const unit = useMemo(() => ring(1), [])
  const inner = useMemo(() => ring(lo), [lo])
  const outer = useMemo(() => ring(hi), [hi])
  const median = model.halfLives[Math.floor(model.halfLives.length / 2)]

  const joined = useMemo(
    () => ({
      x: model.responses.flatMap(() => [...STEPS, NaN]),
      y: model.responses.flatMap((r) => [...r, NaN]),
    }),
    [model.responses],
  )
  const respRange = useHeldRange(fitRange(joined.y), `${normalise}`)
  const yRange = useHeldRange(fitRange([...U, ...model.scan]), `${normalise}-${seed}`)
  const kerRange = useHeldRange(fitRange(model.kernel), `${normalise}-${seed}`)

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', ...unit, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'ring', ...inner, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'ring', ...outer, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
          points([{ name: 'eigenvalue $\\lambda$', x: model.ev.re, y: model.ev.im, colour: tk.tab0 }]),
          // The two lines' labels, below their handles: r_min's to the left of its line and r_max's to the right, so
          // the labels stay apart however close the radii (as the handles' own labels, both sat right and collided).
          points([
            {
              x: [rMin],
              y: [1.1],
              labels: ['$r_{\\min}$'],
              labelColour: tk.fg,
              labelPosition: 'left',
              labelOffset: [-4, 30],
              symbol: 'none',
            },
          ]),
          points([
            {
              x: [rMax],
              y: [1.1],
              labels: ['$r_{\\max}$'],
              labelColour: tk.fg,
              labelPosition: 'right',
              labelOffset: [4, 30],
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\mathrm{Re}\\,\\lambda$', limits: [-1.1, 1.1] },
          y: { label: '$\\mathrm{Im}\\,\\lambda$', limits: [-1.1, 1.1] },
        },
      ),
    [unit, inner, outer, model.ev, rMin, rMax, tk],
  )
  const buildResponses = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'state impulse response', ...joined, colour: tk.tab0, width: 1, opacity: 0.45 }])], {
        figure: fig,
        x: { label: 'step $k$', limits: [0, T - 1] },
        y: { label: '$\\mathrm{Re}(\\gamma \\lambda^k)$', limits: respRange },
      }),
    [joined, respRange, tk],
  )
  const buildKernel = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'kernel $K_k = \\mathrm{Re} \\sum C \\gamma \\lambda^k B$',
              x: STEPS,
              y: model.kernel,
              colour: tk.tab3,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step $k$', limits: [0, T - 1] },
          y: { label: 'kernel $K_k$', limits: kerRange },
        },
      ),
    [model.kernel, kerRange, tk],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input $u$', x: STEPS, y: U, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'scan', x: STEPS, y: model.scan, colour: tk.tab1 },
          ]),
          points([{ name: 'convolution', x: STEPS, y: model.conv, colour: tk.tab2, size: 5 }]),
        ],
        { figure: fig, x: { label: 'step $k$', limits: [0, T - 1] }, y: { label: '$y_k$', limits: yRange } },
      ),
    [model.scan, model.conv, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Eigenvalues on a ring set the memory of a linear recurrence"
      caption="The linear recurrent unit draws $n$ eigenvalues uniformly on the ring $r_{\min} \le |\lambda| \le r_{\max}$ of the complex plane, with phases from 0 to the maximum. Drag the lines labelled $r_{\min}$ and $r_{\max}$ along the real axis. Each state's impulse response $\mathrm{Re}(\gamma\lambda^k)$ decays by $|\lambda|$ per step and rotates by the phase. The input is 32 steps of noise followed by silence: the output keeps ringing for as long as the slowest eigenvalue remembers. The kernel $K_k$ sums the responses with the output weights $C$. The scan (line) and the convolution with that kernel (dots) give the same output. Switch off the normalisation to see the state gain $1/(1 - |\lambda|^2)$ blow up as $r_{\max}$ approaches 1."
      controls={
        <>
          <NumberField
            label="max phase ($\times \pi$)"
            value={phase}
            onChange={(v) => set({ phase: v })}
            min={0.02}
            max={2}
            step={0.01}
            ladder={[0.1, 1, 2]}
          />
          <NumberField
            label="states $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={64}
            step={1}
            integer
            ladder={[4, 16, 64]}
          />
          <Toggle
            label="normalise inputs by $\gamma = \sqrt{1 - |\lambda|^2}$"
            value={normalise}
            onChange={(v) => set({ normalise: v })}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            step={1}
            integer
            ladder={[0, 1, 2]}
          />
        </>
      }
      readouts={[
        { label: 'median half-life $\\ln 0.5 / \\ln|\\lambda|$', value: `${formatNumber(median)} steps` },
        { label: 'mean white-noise state gain', value: formatNumber(model.gain) },
        {
          label: 'max |scan − convolution|',
          value: model.error < 1e-9 ? '0 (round-off)' : model.error.toExponential(1),
        },
      ]}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPlane}
          overlay={
            <>
              <DraggableLine
                colour={tk.tab4}
                axis="x"
                value={rMin}
                onChange={(v) => set({ rMin: snap(v, 0.001) })}
                min={0}
                max={0.999}
                step={0.001}
              />
              <DraggableLine
                colour={tk.tab4}
                axis="x"
                value={rMax}
                onChange={(v) => set({ rMax: snap(v, 0.0001) })}
                min={0.01}
                max={0.9999}
                step={0.0001}
              />
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildResponses} />
        <ResponsiveChart className="min-w-0" aspect={1.6} build={buildKernel} />
        <ResponsiveChart className="min-w-0" aspect={1.6} build={buildOutput} />
      </div>
    </FigureFrame>
  )
}
