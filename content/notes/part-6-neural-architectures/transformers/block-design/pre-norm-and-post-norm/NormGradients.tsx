import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, useHeldRange, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { D, H, SEEDS, simulateNormStack, T } from '../_shared/norm-stack'

const DEPTHS = ['6', '12', '24', '48'] as const
type Depth = (typeof DEPTHS)[number]
const DEPTH_OPTIONS = DEPTHS.map((d) => ({ value: d, label: d }))
type View = 'grad' | 'rms'
const VIEWS: { value: View; label: string }[] = [
  { value: 'grad', label: 'gradient norm' },
  { value: 'rms', label: 'residual RMS' },
]

/** Gradient norms and residual-stream scale per layer at initialisation, post-norm against pre-norm. */
export function NormGradients() {
  const tk = useTokens()
  const { values, set } = useParams({ depth: '12' as Depth, view: 'grad' as View })
  const L = Number(values.depth)
  const sims = useMemo(() => ({ post: simulateNormStack(L, 'post'), pre: simulateNormStack(L, 'pre') }), [L])
  const layers = useMemo(() => Array.from({ length: L }, (_, i) => i + 1), [L])
  const post = values.view === 'grad' ? sims.post.grad : sims.post.rms
  const pre = values.view === 'grad' ? sims.pre.grad : sims.pre.rms
  const xRange = useHeldRange(fitRange(layers, [0, 1], 0.02))
  const yRange =
    values.view === 'rms'
      ? ([0, fitRange([0, ...post, ...pre], [0, 1], 0.02)[1]] as const)
      : fitRange([...post, ...pre], [0, 1], 0.02)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'post-norm', x: layers, y: post, colour: tk.tab0 },
            { name: 'pre-norm', x: layers, y: pre, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'layer', limits: xRange },
          y: { label: values.view === 'grad' ? 'gradient norm' : 'residual-stream RMS', limits: yRange },
        },
      ),
    [layers, post, pre, xRange, yRange, values.view, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Post-norm and pre-norm at initialisation"
      caption={`A stack of $L$ residual blocks, each a ReLU feed-forward branch of width ${D} → ${H} → ${D}, run on ${T} random tokens with fan-in initialisation and a random linear loss on the output. "Gradient" is the Frobenius norm of the loss gradient with respect to each block's second weight matrix. In the post-norm stack the last layer's gradient does not depend on $L$. In the pre-norm stack the residual stream grows with depth, the final normalisation divides by its size, and the last layer's gradient shrinks roughly as $1/\\sqrt{L}$. Averaged over ${SEEDS} random draws.`}
      controls={
        <>
          <Choice label="depth $L$" value={values.depth} options={DEPTH_OPTIONS} onChange={(v) => set({ depth: v })} />
          <Choice label="show" width="auto" value={values.view} options={VIEWS} onChange={(v) => set({ view: v })} />
        </>
      }
      readouts={[
        {
          label: 'last-layer gradient, post / pre',
          value: formatNumber(sims.post.grad[L - 1] / sims.pre.grad[L - 1]),
        },
        { label: 'pre-norm residual RMS at layer $L$', value: formatNumber(sims.pre.rms[L - 1]) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
