/**
 * Specimens of omai-engine's channel computations: the capacity of a discrete memoryless channel by the traced
 * Blahut–Arimoto algorithm (its two bounds per iteration and the capacity-achieving input), and the rate–distortion
 * curve of a binary source under Hamming distortion, one Blahut run per slope.
 */
import {
  binaryEntropy,
  binaryErasureChannel,
  binarySymmetricChannel,
  blahutArimotoAlgorithm,
  channelMutualInformation,
  rateDistortionCurve,
  zChannel,
} from 'omai-engine/information'
import { item } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import { type Figure, unionRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'

/** The binary entropy in bits. */
const h2 = (p: number) => item(binaryEntropy(p, { base: 2 }))

// ── Blahut–Arimoto capacity ──────────────────────────────────────────────────────────────────────────────────────────

type ChannelName = 'binary symmetric' | 'binary erasure' | 'Z channel' | 'noisy typewriter (5)' | 'asymmetric 3 × 3'
const CHANNELS: { value: ChannelName; label: string }[] = (
  ['binary symmetric', 'binary erasure', 'Z channel', 'noisy typewriter (5)', 'asymmetric 3 × 3'] as const
).map((value) => ({ value, label: value }))

/** The transition matrix W[x][y] = P(y | x) of a channel, and its capacity in bits where a closed form exists. */
function channelOf(name: ChannelName, e: number): { W: number[][]; exact?: number } {
  const named = (c: { transition: unknown; capacity: number }, W: number[][]) => ({ W, exact: c.capacity })
  switch (name) {
    case 'binary symmetric':
      return named(binarySymmetricChannel(e, { base: 2 }), [
        [1 - e, e],
        [e, 1 - e],
      ])
    case 'binary erasure':
      // Outputs 0, 1 and the erasure, in omai's order.
      return named(binaryErasureChannel(e, { base: 2 }), [
        [1 - e, 0, e],
        [0, 1 - e, e],
      ])
    case 'Z channel':
      // A 1 turns into a 0 with probability e: capacity log₂(1 + (1 − e) e^{e/(1−e)}).
      return named(zChannel(e, { base: 2 }), [
        [1, 0],
        [e, 1 - e],
      ])
    case 'noisy typewriter (5)':
      return {
        W: Array.from({ length: 5 }, (_, i) =>
          Array.from({ length: 5 }, (_, j) => (j === i ? 1 - e : j === (i + 1) % 5 ? e : 0)),
        ),
      }
    case 'asymmetric 3 × 3':
      return {
        W: [
          [1 - e, e / 2, e / 2],
          [e / 4, 1 - e / 2, e / 4],
          [0.1, 0.3, 0.6],
        ],
      }
  }
}

const MAX_STEPS = 200
const TOL = 1e-12

export function CapacitySpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ name: 'Z channel' as ChannelName, e: 0.3 })
  const { name, e } = v
  const { W, exact } = useMemo(() => channelOf(name, e), [name, e])
  const run = useMemo(() => {
    const x: number[] = []
    const upper: number[] = []
    const lower: number[] = []
    const information: number[] = []
    let input: number[] = []
    let status = ''
    for (const s of iterate(blahutArimotoAlgorithm(W, { tol: TOL }), { maxSteps: MAX_STEPS, seed: 0 })) {
      x.push(s.t)
      upper.push(s.state.upper / Math.LN2)
      lower.push(s.state.lower / Math.LN2)
      input = Array.from(s.state.input)
      information.push(item(channelMutualInformation(input, W, { base: 2 })))
      if (s.status !== undefined) status = s.status
    }
    return { x, upper, lower, information, input, status }
  }, [W])
  const last = run.x.length - 1
  const bitsRange = useHeldRange(
    unionRange([
      [0, 0],
      [Math.min(...run.lower), Math.max(...run.upper)],
    ]) ?? [0, 1],
    name,
  )
  const stepRange = useHeldRange([0, Math.max(1, last)])
  const top = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'upper bound maxₓ D(W‖q)', x: run.x, y: run.upper, colour: slot(t, 0), width: 2 },
            { name: 'lower bound log Σ p e^D', x: run.x, y: run.lower, colour: slot(t, 1), width: 2 },
            { name: 'I(p; W)', x: run.x, y: run.information, colour: slot(t, 2), width: 2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'iteration', limits: stepRange }, y: { label: 'bits', limits: bitsRange } },
      ),
    [run, stepRange, bitsRange, t],
  )
  const bottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            W.map((_, i) => String(i)),
            [{ name: 'capacity-achieving p(x)', values: run.input, colour: slot(t, 0) }],
          ),
        ],
        {
          figure: fig,
          x: { label: 'input symbol x' },
          y: { label: 'p(x)', limits: [0, 1] },
          legend: false,
        },
      ),
    [W, run, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      purpose="Blahut–Arimoto finds a channel's capacity by alternating between the input distribution and the output it induces; an upper and a lower bound squeeze the capacity from both sides."
      title="Blahut–Arimoto: channel capacity"
      controls={
        <>
          <Select label="channel" value={name} options={CHANNELS} onChange={(n) => set({ name: n })} />
          <NumberField label="noise e" value={e} onChange={(x) => set({ e: x })} min={0} max={0.99} step={0.01} />
        </>
      }
      readouts={[
        { label: 'capacity (bits)', value: formatValue(run.lower[last] ?? Number.NaN) },
        ...(exact !== undefined ? [{ label: 'closed form', value: formatValue(exact) }] : []),
        { label: 'iterations', value: String(last) },
        { label: 'stopped', value: run.status },
      ]}
      caption="Top: the bounds per iteration; bottom: the capacity-achieving input distribution. Each step reweights the input by exp D(W(·|x) ‖ q); the bounds squeeze the capacity from both sides and the run stops when they meet within 10⁻¹² nats. Every tenth step omai's algorithm also tries a Newton refinement on the input's support."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={top} />
        <ResponsiveChart aspect={720 / 170} narrowAspect={2} build={bottom} />
      </div>
    </FigureFrame>
  )
}

// ── Rate–distortion ──────────────────────────────────────────────────────────────────────────────────────────────────

const BETAS = Array.from({ length: 60 }, (_, i) => 0.05 * 1.12 ** i)
const HAMMING = [
  [0, 1],
  [1, 0],
]

export function RateDistortionSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ p: 0.3 })
  const { p } = v
  const curve = useMemo(() => rateDistortionCurve([1 - p, p], HAMMING, BETAS, { base: 2 }), [p])
  const closed = useMemo(() => {
    const ds = Array.from({ length: 200 }, (_, i) => (Math.min(p, 1 - p) * i) / 199)
    return { x: ds, y: ds.map((d) => h2(p) - h2(d)) }
  }, [p])
  const pts = useMemo(() => ({ x: curve.map((c) => c.distortion), y: curve.map((c) => c.rate) }), [curve])
  const dRange = useHeldRange([0, Math.max(...pts.x, ...closed.x)])
  const rRange = useHeldRange([0, Math.max(...pts.y, ...closed.y)])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'Blahut–Arimoto points', x: pts.x, y: pts.y, colour: slot(t, 0) }]),
          lines([{ name: 'H(p) − H(D)', x: closed.x, y: closed.y, colour: slot(t, 1), width: 2, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'distortion D', limits: dRange }, y: { label: 'rate R (bits)', limits: rRange } },
      ),
    [pts, closed, dRange, rRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      purpose="Allowing a fraction D of bits to be wrong lowers the rate needed to describe a binary source from H(p) to H(p) − H(D); Blahut–Arimoto traces the curve point by point."
      title="Rate–distortion of a binary source under Hamming distortion"
      controls={
        <NumberField label="source p(1)" value={p} onChange={(x) => set({ p: x })} min={0.01} max={0.5} step={0.01} />
      }
      readouts={[
        { label: 'R(0) = H(p) (bits)', value: formatValue(h2(p)) },
        { label: 'all converged', value: String(curve.every((c) => c.converged)) },
      ]}
      caption="Each point is one Blahut–Arimoto run at slope −β; together they trace R(D) = H(p) − H(D) for D ≤ min(p, 1 − p)."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
