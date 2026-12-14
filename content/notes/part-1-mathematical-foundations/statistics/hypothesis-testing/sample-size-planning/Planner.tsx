import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtri } from 'omai-engine/numerics/special'
import { powerTTest, sampleSizeTTest } from 'omai-engine/stats'
import { item } from 'omai-engine/tensor'

const N_MIN = 5
const N_MAX = 500

/** Smallest n per group whose exact two-sample t-test power reaches `target` for effect d, up to 4 · N_MAX. */
function exactN(d: number, alpha: number, target: number): number | undefined {
  const design = { effectSize: d, alpha, kind: 'two-sample' } as const
  if (d <= 0 || powerTTest({ ...design, nobs: N_MAX * 4 }) < target) return undefined
  return Math.ceil(sampleSizeTTest({ ...design, power: target }))
}

/**
 * Minimum detectable effect of a two-sided two-sample comparison of means with n per group, in standard deviations:
 * MDE = (z₁₋α/₂ + z₁₋β)·√(2/n). The readouts also invert it for a target effect, by the same approximation and by
 * exact t-test power.
 */
export function Planner() {
  const tokens = useTokens()
  const { values, set } = useParams({ n: 64, target: 0.5, alpha: 0.05, power: 0.8 })

  const result = useMemo(() => {
    const k = item(ndtri(1 - values.alpha / 2)) + item(ndtri(values.power))
    const ns = Array.from({ length: N_MAX - N_MIN + 1 }, (_, i) => i + N_MIN)
    return {
      k,
      ns,
      mdes: ns.map((m) => k * Math.sqrt(2 / m)),
      approx: Math.ceil((2 * k * k) / (values.target * values.target)),
      exact: exactN(values.target, values.alpha, values.power),
    }
  }, [values.alpha, values.power, values.target])

  const mde = result.k * Math.sqrt(2 / values.n)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'minimum detectable effect', x: result.ns, y: result.mdes, colour: tokens.tab0 },
            {
              name: 'target effect',
              x: [N_MIN, N_MAX],
              y: [values.target, values.target],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'n per group', limits: [0, N_MAX] },
          y: { label: 'effect d (standard deviations)', limits: [0, 2] },
        },
      ),
    [result, values.target, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Minimum detectable effect against sample size"
      caption="The curve is the smallest standardised difference in means that a two-sided two-sample test detects with the chosen power, for $n$ per group. It falls like $1/\sqrt{n}$. Where it crosses the dashed orange target effect is the sample size needed. Drag the line labelled $n$, or use its slider, to read the effect detectable with that many observations."
      controls={
        <>
          <NumberField
            label="n per group"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={N_MIN}
            max={N_MAX}
            step={1}
            integer
          />
          <NumberField
            label="target effect d"
            value={values.target}
            onChange={(v) => set({ target: v })}
            min={0.05}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="significance level α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.005}
            max={0.2}
            step={0.005}
          />
          <NumberField
            label="power 1 − β"
            value={values.power}
            onChange={(v) => set({ power: v })}
            min={0.5}
            max={0.99}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'MDE at this n', value: formatNumber(mde) },
        { label: 'n per group, normal approx.', value: result.approx },
        { label: 'n per group, exact t', value: result.exact ?? `> ${N_MAX * 4}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab2}
            axis="x"
            value={values.n}
            onChange={(v) => set({ n: Math.min(N_MAX, Math.max(N_MIN, Math.round(v))) })}
            min={N_MIN}
            max={N_MAX}
            step={1}
            label="n"
          />
        }
      />
    </FigureFrame>
  )
}
