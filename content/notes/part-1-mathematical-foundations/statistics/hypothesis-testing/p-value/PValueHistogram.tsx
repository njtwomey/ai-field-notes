import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

const STUDIES = 2000
const BINS = 20
const ALPHA_STEP = 0.005

/** An upper axis limit that grows with the data and never shrinks, so the axis holds still. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

const snapAlpha = (v: number): number =>
  Math.min(0.2, Math.max(0.005, Number((Math.round(v / ALPHA_STEP) * ALPHA_STEP).toFixed(3))))

/**
 * Many repeats of a two-sided z-test with effect size δ (in standard deviations) and n observations. The z statistic
 * is drawn from its exact sampling distribution, N(δ√n, 1).
 */
export function PValueHistogram() {
  const tokens = useTokens()
  const { values, set } = useParams({ effect: 0, n: 30, alpha: 0.05, seed: 1 })
  const alpha = values.alpha

  const result = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const shift = values.effect * Math.sqrt(values.n)
    const ps: number[] = []
    let below = 0
    for (let i = 0; i < STUDIES; i++) {
      const z = shift + item(r.normal([]))
      const p = 2 * (1 - item(ndtr(Math.abs(z))))
      ps.push(p)
      if (p < alpha) below++
    }
    const counts = new Array<number>(BINS).fill(0)
    for (const p of ps) counts[Math.min(BINS - 1, Math.floor(p * BINS))]++
    const crit = item(ndtri(1 - alpha / 2))
    const power = 1 - item(ndtr(crit - shift)) + item(ndtr(-crit - shift))
    return { ps, peak: (Math.max(...counts) * BINS) / STUDIES, share: below / STUDIES, power }
  }, [values.effect, values.n, alpha, values.seed])

  const top = useHeldTop(Math.max(1, result.peak))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(result.ps, { bins: BINS, range: [0, 1], density: true, name: 'p-values', colour: tokens.tab0 }),
          lines([{ name: 'uniform density', x: [0, 1], y: [1, 1], colour: tokens.tab2, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'p-value', limits: [0, 1] }, y: { label: 'density', limits: [0, top * 1.05] } },
      ),
    [result.ps, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="2,000 studies, one p-value each"
      caption="With no effect ($\delta = 0$) the p-values are uniform: about $\alpha$ of them fall below $\alpha$ by chance. Add an effect and they pile up near zero; the share below $\alpha$ is then the test's power. The dashed green line is the uniform density. The orange line labelled $\alpha$ marks the significance level: drag it to change it."
      controls={
        <>
          <NumberField
            label="true effect δ (standard deviations)"
            value={values.effect}
            onChange={(v) => set({ effect: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="observations per study n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={200}
            step={1}
            integer
          />
          <NumberField
            label="significance level α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.005}
            max={0.2}
            step={ALPHA_STEP}
          />
          <SeedInput value={values.seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'share with p < α', value: `${(100 * result.share).toFixed(1)}%` },
        {
          label: values.effect === 0 ? 'expected (α)' : 'theoretical power',
          value: `${(100 * (values.effect === 0 ? alpha : result.power)).toFixed(1)}%`,
        },
        { label: 'shift of z, δ√n', value: formatNumber(values.effect * Math.sqrt(values.n)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab1}
            axis="x"
            value={alpha}
            onChange={(v) => set({ alpha: snapAlpha(v) })}
            min={0.005}
            max={0.2}
            step={ALPHA_STEP}
            label="α"
          />
        }
      />
    </FigureFrame>
  )
}
