import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator } from 'omai-engine/random'
import { add, bincount, flatten, mean, softmax, toFlat, topk } from 'omai-engine/tensor'

const TOKENS = 1024
const EXPERTS = 8
const EXPERT_IDS = Array.from({ length: EXPERTS }, (_, i) => i + 1)
// Fixed per-token router noise [TOKENS, EXPERTS], so that only the controls change the routing.
const NOISE = new Generator(11).normal([TOKENS, EXPERTS])

type K = '1' | '2'
const KS: { value: K; label: string }[] = [
  { value: '1', label: 'top-1' },
  { value: '2', label: 'top-2' },
]

/**
 * Router logits are a per-expert preference, scaled by `skew`, plus per-token noise. Expert 1 is the most preferred
 * and expert 8 the least. Returns loads, dropped assignments and the Switch auxiliary loss N Σ f_i P_i.
 */
function route(skew: number, k: number, capacityFactor: number) {
  const preference = EXPERT_IDS.map((_, i) => skew * (1 - (2 * i) / (EXPERTS - 1)))
  const logits = add(NOISE, preference)
  const meanProb = toFlat(mean(softmax(logits, -1), 0))
  const load = toFlat(bincount(flatten(topk(logits, k, -1).indices), EXPERTS))
  const capacity = Math.floor((capacityFactor * k * TOKENS) / EXPERTS)
  const dropped = load.reduce((a, l) => a + Math.max(0, l - capacity), 0)
  const aux = EXPERTS * load.reduce((a, l, i) => a + (l / (k * TOKENS)) * meanProb[i], 0)
  return { load, capacity, dropped: dropped / (k * TOKENS), aux }
}

export function ExpertLoad() {
  const tk = useTokens()
  const { values, set } = useParams({ skew: 1, k: '1' as K, cf: 1.25 })
  const r = useMemo(() => route(values.skew, Number(values.k), values.cf), [values.skew, values.k, values.cf])
  const yRange = useHeldRange([0, fitRange([0, ...r.load, r.capacity], [0, 1], 0.02)[1]])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(EXPERT_IDS, {
            bins: EXPERT_IDS.flatMap((e) => [e - 0.4, e + 0.4]),
            weights: r.load,
            name: 'tokens routed',
            colour: tk.tab0,
            opacity: 1,
          }),
          lines([
            {
              name: 'capacity',
              x: [0.5, EXPERTS + 0.5],
              y: [r.capacity, r.capacity],
              colour: tk.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'expert', limits: [0.5, EXPERTS + 0.5], ticks: { interval: 1 } },
          y: { label: 'tokens', limits: yRange },
        },
      ),
    [r, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Routing 1,024 tokens to 8 experts"
      purpose="Change the router's preference, the experts per token and the capacity factor to see expert load, dropped tokens and the auxiliary loss."
      caption="Each token's router scores are a shared preference for lower-numbered experts plus token-specific noise. With no preference the load is nearly even and the auxiliary loss is near its minimum of 1. As the preference grows, popular experts exceed their capacity and the excess tokens are dropped, while the auxiliary loss rises."
      controls={
        <>
          <NumberField
            label="router preference"
            value={values.skew}
            onChange={(v) => set({ skew: v })}
            min={0}
            max={3}
            step={0.05}
          />
          <Choice label="experts per token" value={values.k} options={KS} onChange={(v) => set({ k: v })} />
          <NumberField
            label="capacity factor"
            value={values.cf}
            onChange={(v) => set({ cf: v })}
            min={1}
            max={2}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'capacity per expert', value: `${r.capacity} tokens` },
        { label: 'assignments dropped', value: `${formatNumber(100 * r.dropped)}%` },
        { label: '$N \\sum_i f_i P_i$', value: formatNumber(r.aux) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
