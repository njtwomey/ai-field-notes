import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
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
import { Button } from '@/components/ui/button'
import { normal } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'
import { metricsAt, posterior, scoreForPosterior } from '../_shared/binormal'

const S = toFlat(linspace(-4, 7, 301))
/** The negative score density N(0, 1) on S, one vector call. */
const NEG = toFlat(normal(0, 1).prob(S))
const T_STEP = 0.01
const snapT = (v: number) => Number((Math.round(Math.min(7, Math.max(-4, v)) / T_STEP) * T_STEP).toFixed(2))

/**
 * Two class-conditional score densities, optionally scaled by the class priors, with a draggable decision threshold.
 * Shaded areas are the false positives (negatives right of the threshold) and false negatives (positives left of it).
 */
export function ThresholdExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({
    pi: 0.05,
    d: 2,
    costRatio: 20,
    t: scoreForPosterior(0.5, 0.05, 2),
    joint: true as boolean,
  })

  const pStar = 1 / (1 + state.costRatio)
  const sStar = scoreForPosterior(pStar, state.pi, state.d)
  const sHalf = scoreForPosterior(0.5, state.pi, state.d)
  const top = state.joint ? 0.42 * Math.max(1 - state.pi, state.pi) : 0.42
  const pos = useMemo(() => toFlat(normal(state.d, 1).prob(S)), [state.d])

  const build = useCallback(
    (fig: Figure) => {
      const wNeg = state.joint ? 1 - state.pi : 1
      const wPos = state.joint ? state.pi : 1
      const neg = NEG.map((p) => wNeg * p)
      const posW = pos.map((p) => wPos * p)
      const right = S.map((s, i) => (s >= state.t ? i : -1)).filter((i) => i >= 0)
      const left = S.map((s, i) => (s <= state.t ? i : -1)).filter((i) => i >= 0)
      return cartesian(
        [
          lines([
            { name: 'negatives', x: S, y: neg, colour: t.tab0 },
            { name: 'positives', x: S, y: posW, colour: t.tab1 },
            ...(right.length > 0
              ? [
                  {
                    name: 'false positives',
                    x: right.map((i) => S[i]),
                    y: right.map((i) => neg[i]),
                    colour: t.tab0,
                    area: true,
                  },
                ]
              : []),
            ...(left.length > 0
              ? [
                  {
                    name: 'false negatives',
                    x: left.map((i) => S[i]),
                    y: left.map((i) => posW[i]),
                    colour: t.tab1,
                    area: true,
                  },
                ]
              : []),
            { name: 'cost-optimal threshold', x: [sStar, sStar], y: [0, top], dash: 'dashed', colour: t.tab2 },
            { name: 'posterior 0.5', x: [sHalf, sHalf], y: [0, top], dash: 'dashed', colour: t.muted, width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'score $s$', limits: [-4, 7] },
          y: { label: state.joint ? 'prior × density' : 'density', limits: [0, top] },
        },
      )
    },
    [state.joint, state.pi, state.t, pos, sStar, sHalf, top, t],
  )

  const m = metricsAt(state.t, state.pi, state.d)
  const cost = m.fpRate + state.costRatio * m.fnRate
  const best = metricsAt(sStar, state.pi, state.d)
  const bestCost = best.fpRate + state.costRatio * best.fnRate

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Moving the threshold"
      caption="Scores are $\mathcal{N}(0, 1)$ for negatives and $\mathcal{N}(d, 1)$ for positives. With the switch on, each density is scaled by its class prior, so the areas are the joint probabilities that the metrics count. Drag the threshold. The dashed coloured line is the cost-optimal threshold for a false negative costing $c$ times a false positive; the grey dashed line is where the posterior is 0.5. Lower the prevalence and watch the positive hump shrink and the posterior-0.5 line run off to the right."
      controls={
        <>
          <NumberField
            label="prevalence $\pi$"
            value={state.pi}
            onChange={(v) => set({ pi: v })}
            min={0.005}
            max={0.5}
            step={0.005}
          />
          <NumberField
            label="separation $d$"
            value={state.d}
            onChange={(v) => set({ d: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
          <NumberField
            label="cost ratio $c = c_{FN} / c_{FP}$"
            value={state.costRatio}
            onChange={(v) => set({ costRatio: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="threshold on the score"
            value={state.t}
            onChange={(v) => set({ t: v })}
            min={-4}
            max={7}
            step={T_STEP}
          />
          <Toggle label="scale densities by prior" value={state.joint} onChange={(v) => set({ joint: v })} />
          <Button variant="outline" size="sm" onClick={() => set({ t: sStar })}>
            Snap to cost-optimal
          </Button>
        </>
      }
      readouts={[
        { label: 'posterior at threshold', value: formatNumber(posterior(state.t, state.pi, state.d)) },
        { label: 'optimal posterior threshold', value: formatNumber(pStar) },
        { label: 'precision', value: formatNumber(m.precision) },
        { label: 'recall', value: formatNumber(m.recall) },
        { label: '$F_1$', value: formatNumber(m.f1) },
        { label: 'balanced accuracy', value: formatNumber(m.balancedAccuracy) },
        { label: 'expected cost ($c_{FP} = 1$)', value: formatNumber(cost) },
        { label: 'minimum expected cost', value: formatNumber(bestCost) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={state.t}
            min={-4}
            max={7}
            step={T_STEP}
            label="threshold"
            onChange={(v) => set({ t: snapT(v) })}
          />
        }
      />
    </FigureFrame>
  )
}
