import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'

/**
 * Peak memory of reverse mode on a chain of n layers when a checkpoint is stored every s layers: ⌈n/s⌉ checkpoints plus
 * the s activations of the segment being recomputed. Storing everything (s = 1) and storing almost nothing (s = n)
 * both cost n; the minimum, about 2√n, is at s ≈ √n.
 */
export function CheckpointTradeoff() {
  const tokens = useTokens()
  const { values, set } = useParams({ n: 100, s: 10 })
  const { n } = values
  const segment = Math.min(values.s, n)

  const memory = (k: number) => Math.ceil(n / k) + k
  const curve = useMemo(() => {
    const xs = Array.from({ length: n }, (_, i) => i + 1)
    return { x: xs, y: xs.map((k) => Math.ceil(n / k) + k) }
  }, [n])

  // The segment length is a position on the x-axis, so it is dragged directly.
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'peak memory (activations stored)', ...curve, colour: tokens.tab0 },
            { name: 'store everything', x: [1, n], y: [n, n], colour: tokens.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'segment length s (layers between checkpoints)', limits: [1, n] },
          y: { label: 'activations held at once', limits: [0, n + 2] },
        },
      ),
    [curve, n, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Memory against recomputation"
      caption="A chain of $n$ layers, with a checkpoint every $s$ layers. The backward pass recomputes one segment at a time from its checkpoint, so peak memory is the $\lceil n/s \rceil$ checkpoints plus the $s$ activations of one segment. Drag $s$: storing every activation ($s = 1$) costs about $n$, and so does checkpointing only the input ($s = n$). The minimum, about $2\sqrt{n}$, is at $s \approx \sqrt{n}$, for the price of one extra forward pass."
      controls={
        <>
          <NumberField
            label="layers n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={400}
            step={10}
            integer
          />
          <NumberField
            label="segment length s"
            value={values.s}
            onChange={(v) => set({ s: v })}
            min={1}
            max={400}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'checkpoints ⌈n/s⌉', value: Math.ceil(n / segment) },
        { label: 'peak memory', value: memory(segment) },
        { label: 'store everything', value: n },
        { label: '2√n', value: (2 * Math.sqrt(n)).toFixed(1) },
        { label: 'extra forward passes', value: segment === 1 ? 0 : 1 },
      ]}
    >
      <ResponsiveChart
        aspect={2.25}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab2}
            axis="x"
            value={segment}
            onChange={(x) => set({ s: x })}
            min={1}
            max={n}
            step={1}
            label="s"
          />
        }
      />
    </FigureFrame>
  )
}
