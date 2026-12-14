import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtri, stdtr } from 'omai-engine/numerics/special'
import { item, toFlat } from 'omai-engine/tensor'

const N_MAX = 60

/** An upper axis limit that grows with the data and never shrinks. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * The real Type I error rate of a two-sided "z-test" that plugs the sample standard deviation into the z statistic.
 * With normal data the statistic is exactly t with n − 1 degrees of freedom, so its size is P(|T| > z₁₋α/₂).
 */
export function PlugInSize() {
  const tokens = useTokens()
  const { values, set } = useParams({ alpha: 0.05, n: 10 })

  const result = useMemo(() => {
    const crit = item(ndtri(1 - values.alpha / 2))
    const size = (m: number) => 2 * (1 - item(stdtr(m - 1, crit)))
    const ns = Array.from({ length: N_MAX - 1 }, (_, i) => i + 2)
    const sizes = toFlat(
      stdtr(
        ns.map((m) => m - 1),
        crit,
      ),
    ).map((c) => 2 * (1 - c))
    return { ns, sizes, size }
  }, [values.alpha])

  const top = useHeldTop(Math.max(values.alpha, ...result.sizes))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'z-test with s: actual size', x: result.ns, y: result.sizes, colour: tokens.tab0 },
            {
              name: 't-test: size α',
              x: [2, N_MAX],
              y: [values.alpha, values.alpha],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sample size n', limits: [0, N_MAX] },
          y: { label: 'P(reject | H₀)', limits: [0, top * 1.05] },
        },
      ),
    [result, values.alpha, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Plugging s into a z-test"
      caption="The $z$-test assumes the population standard deviation $\sigma$ is known. Replacing it with the sample standard deviation $s$ and still using the normal critical value rejects a true null too often, because $s$ is itself uncertain. The $t$-test uses the $t$ distribution and has exactly size $\alpha$ for normal data."
      controls={
        <>
          <NumberField
            label="significance level α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.1}
            step={0.005}
          />
          <NumberField
            label="sample size n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={N_MAX}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'actual size at this n', value: formatNumber(result.size(values.n)) },
        { label: 'inflation', value: `${formatNumber(result.size(values.n) / values.alpha)}×` },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
