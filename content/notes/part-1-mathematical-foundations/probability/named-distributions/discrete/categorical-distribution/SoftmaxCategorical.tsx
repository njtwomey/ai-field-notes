import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy as entropyOf } from 'omai-engine/information'
import { item, softmax, toFlat } from 'omai-engine/tensor'

const K = 4
const X_RANGE: [number, number] = [0.5, K + 0.5]
const Y_RANGE: [number, number] = [0, 1]

/** Bars 0.8 wide at each category, as weighted bins with empty gaps between. */
const BAR_EDGES = Array.from({ length: K }, (_, k) => [k + 0.6, k + 1.4]).flat()
const BAR_CENTRES = BAR_EDGES.slice(0, -1).map((e, i) => (e + (BAR_EDGES[i + 1] ?? e)) / 2)

/** Categorical probabilities from logits through a softmax with temperature, with the entropy of the result. */
export function SoftmaxCategorical() {
  const tk = useTokens()
  const { values: state, set } = useParams({ z1: 2, z2: 1, z3: 0, z4: -1, temperature: 1 })

  const { z1, z2, z3, z4 } = state
  const pi = useMemo(() => {
    return toFlat(softmax([z1, z2, z3, z4].map((z) => z / state.temperature)))
  }, [z1, z2, z3, z4, state.temperature])

  const entropy = item(entropyOf(pi))
  const mode = pi.indexOf(Math.max(...pi)) + 1

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(BAR_CENTRES, {
            bins: BAR_EDGES,
            weights: pi.flatMap((p) => [p, 0]).slice(0, -1),
            name: '$\\pi_k$',
            colour: tk.tab0,
          }),
        ],
        { figure: fig, x: { label: 'category $k$', limits: X_RANGE }, y: { label: '$\\pi_k$', limits: Y_RANGE } },
      ),
    [pi, tk],
  )

  const logit = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField label={label} value={value} onChange={onChange} min={-4} max={4} step={0.1} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Softmax to a categorical distribution"
      caption="Each category $k$ has a logit $z_k$. The softmax $\pi_k = \exp(z_k / T) / \sum_j \exp(z_j / T)$ turns the logits into probabilities. Adding the same constant to every logit changes nothing. Low temperature $T$ concentrates the mass on the largest logit; high temperature flattens it towards uniform, where the entropy reaches $\log K$."
      controls={
        <>
          {logit('logit $z_1$', state.z1, (z1) => set({ z1 }))}
          {logit('logit $z_2$', state.z2, (z2) => set({ z2 }))}
          {logit('logit $z_3$', state.z3, (z3) => set({ z3 }))}
          {logit('logit $z_4$', state.z4, (z4) => set({ z4 }))}
          <NumberField
            label="temperature $T$"
            value={state.temperature}
            onChange={(temperature) => set({ temperature })}
            min={0.1}
            max={5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'most likely category', value: mode },
        { label: 'entropy (nats)', value: formatNumber(entropy) },
        { label: 'maximum, $\\log K$', value: formatNumber(Math.log(K)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.6} build={build} />
    </FigureFrame>
  )
}
