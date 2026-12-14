import { useCallback, useMemo } from 'react'
import { binaryEntropy, blahutArimotoAlgorithm, channelMutualInformation } from 'omai-engine/information'
import { item } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const h2 = (p: number) => item(binaryEntropy(p, { base: 2 }))
// The old trace's stop words, so the status readout reads as before.
const STOPPED: Record<string, string> = { converged: 'done', completed: 'limit' }

type ChannelName = 'binary symmetric' | 'binary erasure' | 'Z channel' | 'noisy typewriter (5)' | 'asymmetric 3 × 3'

function channelOf(name: ChannelName, e: number): { W: number[][]; exact?: number } {
  switch (name) {
    case 'binary symmetric':
      return {
        W: [
          [1 - e, e],
          [e, 1 - e],
        ],
        exact: 1 - h2(e),
      }
    case 'binary erasure':
      return {
        W: [
          [1 - e, e, 0],
          [0, e, 1 - e],
        ],
        exact: 1 - e,
      }
    case 'Z channel':
      return {
        W: [
          [1, 0],
          [e, 1 - e],
        ],
        exact: e < 1 ? Math.log2(1 + (1 - e) * e ** (e / (1 - e))) : 0,
      }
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

const CHANNELS: { value: ChannelName; label: string }[] = [
  { value: 'binary symmetric', label: 'Binary Symmetric Channel (BSC)' },
  { value: 'binary erasure', label: 'Binary Erasure Channel (BEC)' },
  { value: 'Z channel', label: 'Z Channel' },
  { value: 'noisy typewriter (5)', label: 'Noisy Typewriter ($K = 5$)' },
  { value: 'asymmetric 3 × 3', label: 'Asymmetric $3 \\times 3$ Channel' },
]

export function ChannelCapacityExplorer() {
  const { values, set } = useParams({ channel: 'Z channel' as ChannelName, noise: 0.3 })
  const tokens = useTokens()
  const { channel: channelType, noise } = values

  const { W, exact } = useMemo(() => channelOf(channelType, noise), [channelType, noise])

  // Every state of the run from the uniform start (step 0), at most 200 reweightings.
  const run = useMemo(() => Array.from(iterate(blahutArimotoAlgorithm(W, { tol: 1e-12 }), { maxSteps: 200 })), [W])

  const last = run[run.length - 1]
  const bounds = useMemo(
    () => ({
      x: run.map((s) => s.t),
      upper: run.map((s) => s.state.upper / Math.LN2),
      lower: run.map((s) => s.state.lower / Math.LN2),
      information: run.map((s) => item(channelMutualInformation(s.state.input, W, { base: 2 }))),
    }),
    [run, W],
  )

  const inputDist = useMemo(
    () => ({
      x: W.map((_, i) => i),
      y: Array.from(last.state.input),
    }),
    [W, last],
  )

  const capacityBits = last.state.lower / Math.LN2
  const stopped = last.status ?? 'completed'

  const buildBounds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Upper bound $\\max_x D$', x: bounds.x, y: bounds.upper, colour: tokens.tab0 },
            { name: 'Lower bound $\\log \\sum p \\exp(D)$', x: bounds.x, y: bounds.lower, colour: tokens.tab1 },
            { name: '$I(p; W)$ current', x: bounds.x, y: bounds.information, colour: tokens.tab2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'Upper & lower bounds on capacity',
          x: { label: 'iteration $k$' },
          y: { label: 'information (bits)' },
        },
      ),
    [bounds, tokens],
  )
  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(inputDist.x, {
            bins: inputDist.x.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: inputDist.y,
            name: '$p^*(x)$',
            colour: tokens.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          title: 'Capacity-achieving input distribution $p^*(x)$',
          x: { label: 'input symbol $x$', limits: [-0.5, W.length - 0.5], ticks: { interval: 1 } },
          y: { label: '$p^*(x)$', limits: [0, 1] },
        },
      ),
    [inputDist, W.length, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Blahut–Arimoto algorithm: channel capacity"
      purpose="Visualize iterative convergence of Blahut–Arimoto bounds towards channel capacity and the capacity-achieving input distribution across canonical noisy discrete channels."
      caption="Left: over the Blahut–Arimoto iterations from a uniform input, the lower bound $\log \sum p \exp(D(W(\cdot|x) \,\|\, q))$ (orange) and the upper bound $\max_x D(W(\cdot|x) \,\|\, q)$ (blue) squeeze the capacity $C = \max_p I(X; Y)$ until they meet at the optimal mutual information; the dashed green line is the mutual information of the current input. Right: the capacity-achieving input distribution $p^*(x)$."
      controls={
        <>
          <Select
            width="auto"
            label="Discrete channel"
            value={channelType}
            onChange={(v) => set({ channel: v })}
            options={CHANNELS}
          />
          <NumberField
            label="Noise transition error $e$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'capacity (bits)', value: formatNumber(capacityBits) },
        ...(exact !== undefined ? [{ label: 'analytical closed form', value: formatNumber(exact) }] : []),
        { label: 'iterations', value: last.t },
        { label: 'status', value: STOPPED[stopped] ?? stopped },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildBounds} />
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildInput} />
      </div>
    </FigureFrame>
  )
}
