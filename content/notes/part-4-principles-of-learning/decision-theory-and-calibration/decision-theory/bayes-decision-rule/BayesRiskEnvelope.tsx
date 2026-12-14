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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const P = toFlat(linspace(0, 1, 201))

/**
 * Conditional risk of each action as a function of the posterior p = P(y = 1 | x) for a binary problem: predicting
 * negative costs p·c_FN, predicting positive costs (1 − p)·c_FP, and deferring costs d whatever the class. The Bayes
 * rule takes the lowest line, so the Bayes risk is their lower envelope, a concave function of p.
 */
export function BayesRiskEnvelope() {
  const { values, set } = useParams({ cfp: 1, cfn: 4, d: 0.6, defer: true as boolean, p: 0.3 })
  const { cfp, cfn, d, defer, p } = values

  const r = useMemo(() => {
    const neg = P.map((q) => q * cfn)
    const pos = P.map((q) => (1 - q) * cfp)
    const def = P.map(() => d)
    const env = P.map((_, i) => Math.min(neg[i], pos[i], defer ? def[i] : Infinity))
    return { neg, pos, def, env }
  }, [cfp, cfn, d, defer])

  const risks = {
    'predict negative': p * cfn,
    'predict positive': (1 - p) * cfp,
    ...(defer ? { defer: d } : {}),
  }
  const best = Object.entries(risks).reduce((a, b) => (b[1] < a[1] ? b : a))
  const threshold = cfp / (cfp + cfn)
  const top = Math.max(cfp, cfn) * 1.05

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'predict negative: $p \\, c_{\\mathrm{FN}}$', x: P, y: r.neg, colour: t.tab0, width: 2 },
            { name: 'predict positive: $(1 - p) \\, c_{\\mathrm{FP}}$', x: P, y: r.pos, colour: t.tab1, width: 2 },
            ...(defer ? [{ name: 'defer: $d$', x: P, y: r.def, colour: t.tab2, width: 2 }] : []),
            { name: 'Bayes risk (lower envelope)', x: P, y: r.env, colour: t.fg, width: 2 },
          ]),
          points([{ name: 'this case', x: [p], y: [best[1]], colour: t.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'posterior $p = P(y = 1 \\mid x)$', limits: [0, 1] },
          y: { label: 'expected loss of the action', limits: [0, top] },
        },
      ),
    [r, defer, p, best, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Bayes rule takes the lowest expected loss"
      caption="Each line is the expected loss of one action for a case whose posterior probability of being positive is $p$. The Bayes rule picks the lowest line, so the minimum expected loss (ink line) is the lower envelope of straight lines and therefore concave in $p$. Without the defer action, the two error lines cross at $p^* = c_{\mathrm{FP}} / (c_{\mathrm{FP}} + c_{\mathrm{FN}})$. Drag the vertical line to move the case's posterior; change the costs and watch the crossings move."
      controls={
        <>
          <NumberField
            label="false-positive cost $c_{\mathrm{FP}}$"
            value={cfp}
            onChange={(v) => set({ cfp: v })}
            min={0.1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="false-negative cost $c_{\mathrm{FN}}$"
            value={cfn}
            onChange={(v) => set({ cfn: v })}
            min={0.1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="cost of deferring $d$"
            value={d}
            onChange={(v) => set({ d: v })}
            min={0.05}
            max={3}
            step={0.05}
          />
          <Toggle label="allow deferring" value={defer} onChange={(v) => set({ defer: v })} />
        </>
      }
      readouts={[
        { label: 'p', value: formatNumber(p) },
        { label: 'Bayes action', value: best[0] },
        { label: 'its expected loss', value: formatNumber(best[1]) },
        { label: '$p^*$ without deferring', value: formatNumber(threshold) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0}
            max={1}
            step={0.005}
            label="posterior $p$"
          />
        }
      />
    </FigureFrame>
  )
}
