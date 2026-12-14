import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gaussianSmoother, kernelAttention, samplePairs, SPAN } from '../_shared/kernel-attention'

const PAIRS = 10
const LIMIT = SPAN + 0.5
const GRID = Array.from({ length: 241 }, (_, i) => -LIMIT + (2 * LIMIT * i) / 240)
/** Half-width of one weight bar; keys are at least 0.3 apart, so two bars side by side never overlap. */
const BAR = 0.07

const clampQuery = (x: number) => Math.min(LIMIT, Math.max(-LIMIT, x))

/** Softmax attention over scalar keys against a Gaussian-kernel smoother, with a draggable query. */
export function AttentionSmoother() {
  const t = useTokens()
  const { values, set } = useParams({ h: 0.5, query: 0.6, showDot: true as boolean, seed: 1 })
  const { h, query, showDot, seed } = values
  const tau = h * h
  const pairs = useMemo(() => samplePairs(seed, PAIRS), [seed])

  const curves = useMemo(
    () => ({ attention: kernelAttention(pairs, GRID, tau), smoother: gaussianSmoother(pairs, GRID, h) }),
    [pairs, tau, h],
  )
  const atQuery = useMemo(() => {
    const a = kernelAttention(pairs, [query], tau)
    const nw = gaussianSmoother(pairs, [query], h)[0]
    const distance = a.distance.weights[0]
    return {
      distance,
      dot: a.dot.weights[0],
      outDistance: a.distance.output[0],
      outDot: a.dot.output[0],
      nw,
      effective: 1 / distance.reduce((s, w) => s + w * w, 0),
    }
  }, [pairs, query, tau, h])

  const onDrag = useCallback((x: number) => set({ query: clampQuery(x) }), [set])
  const handle = (
    <DraggableLine axis="x" value={query} onChange={onDrag} min={-LIMIT} max={LIMIT} label="query" colour={t.tab3} />
  )

  const top = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'attention, scores $-(q - k)^2/2\\tau$',
              x: GRID,
              y: curves.attention.distance.output,
              colour: t.tab1,
              width: 2.5,
            },
            {
              name: 'Nadaraya–Watson, Gaussian $h$',
              x: GRID,
              y: curves.smoother,
              colour: t.fg,
              width: 1.5,
              dash: 'dashed',
            },
            ...(showDot
              ? [
                  {
                    name: 'attention, scores $q k/\\tau$',
                    x: GRID,
                    y: curves.attention.dot.output,
                    colour: t.tab2,
                    width: 2,
                  },
                ]
              : []),
          ]),
          points([
            { name: 'key–value pairs', x: pairs.keys, y: pairs.values, colour: t.tab0, size: 8 },
            {
              name: 'outputs at the query',
              x: showDot ? [query, query] : [query],
              y: showDot ? [atQuery.outDistance, atQuery.outDot] : [atQuery.outDistance],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'key $k$, query $q$', limits: [-LIMIT, LIMIT] },
          y: { label: 'value', limits: [-1.8, 1.8] },
        },
      ),
    [curves, pairs, query, atQuery, showDot, t],
  )

  const bottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(pairs.keys, {
            bins: pairs.keys.flatMap((k) => (showDot ? [k - 2 * BAR, k] : [k - BAR, k + BAR])),
            weights: atQuery.distance,
            name: 'weights, scores $-(q - k)^2/2\\tau$',
            colour: t.tab1,
            opacity: 1,
          }),
          ...(showDot
            ? [
                histogram(pairs.keys, {
                  bins: pairs.keys.flatMap((k) => [k, k + 2 * BAR]),
                  weights: atQuery.dot,
                  name: 'weights, scores $q k/\\tau$',
                  colour: t.tab2,
                  opacity: 1,
                }),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'key $k$', limits: [-LIMIT, LIMIT] },
          y: { label: 'weight', limits: [0, 1] },
        },
      ),
    [pairs, atQuery, showDot, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Attention as a kernel smoother"
      caption="Ten scalar key–value pairs (blue points). Drag the vertical line to move the query $q$. Top: the attention output for every query. With scores $-(q - k)^2/2\tau$, which are the dot-product scores $q k/\tau$ plus the key-norm bias $-k^2/2\tau$, attention is the Nadaraya–Watson smoother with a Gaussian kernel of bandwidth $h = \sqrt{\tau}$, and the two curves coincide. With the plain dot-product scores $q k/\tau$ the weights grow with $k$ rather than with closeness to $q$, so the output jumps between the values of the outermost keys. Bottom: the weights of the query on each key; every set sums to 1. Lower $h$ to sharpen the weights towards the nearest key."
      controls={
        <>
          <NumberField
            label="bandwidth $h$ ($\tau = h^2$)"
            value={h}
            onChange={(v) => set({ h: v })}
            min={0.1}
            max={2}
            step={0.05}
          />
          <NumberField label="query $q$" value={query} onChange={(v) => set({ query: clampQuery(v) })} step={0.05} />
          <Toggle label="dot-product scores" value={showDot} onChange={(v) => set({ showDot: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'temperature τ', value: formatNumber(tau) },
        { label: 'attention output, distance scores', value: formatNumber(atQuery.outDistance) },
        { label: 'Nadaraya–Watson', value: formatNumber(atQuery.nw) },
        { label: 'attention output, dot-product scores', value: formatNumber(atQuery.outDot) },
        { label: 'effective number of keys 1/Σw²', value: formatNumber(atQuery.effective) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={top} overlay={handle} />
      <ResponsiveChart aspect={720 / 180} narrowAspect={1.8} build={bottom} overlay={handle} />
    </FigureFrame>
  )
}
