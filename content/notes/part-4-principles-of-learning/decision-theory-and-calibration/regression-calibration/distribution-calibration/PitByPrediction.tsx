import { useCallback, useMemo } from 'react'
import { cartesian, histogram, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { ndtr } from 'omai-engine/numerics/special'
import { ecdf } from 'omai-engine/stats'
import { item, toFlat } from 'omai-engine/tensor'

const PER_GROUP = 3000
const BINS = 10

/**
 * Quantile calibration is marginal; distribution calibration conditions on the prediction. Two groups of cases have true
 * noise N(0, 0.5²) and N(0, 1.5²). The model predicts N(0, s_A²) for the first group and N(0, s_B²) for the second. PIT
 * histograms are shown pooled and for each predicted distribution, optionally after a global quantile recalibration
 * (the empirical cdf of the pooled PIT values, which is what isotonic recalibration converges to).
 */
export function PitByPrediction() {
  const { values, set } = useParams({ sA: 1.5, sB: 0.5, recal: true as boolean })
  const { sA, sB, recal } = values

  const r = useMemo(() => {
    const g = new Generator(21)
    const pitA: number[] = []
    const pitB: number[] = []
    for (let i = 0; i < PER_GROUP; i++) pitA.push(item(ndtr((0.5 * item(g.normal([]))) / sA)))
    for (let i = 0; i < PER_GROUP; i++) pitB.push(item(ndtr((1.5 * item(g.normal([]))) / sB)))
    let a = pitA
    let b = pitB
    if (recal) {
      // Empirical cdf of the pooled PIT values: the fraction of pooled values at or below u.
      const pooled = ecdf([...pitA, ...pitB])
      a = toFlat(pooled.evaluate(pitA))
      b = toFlat(pooled.evaluate(pitB))
    }
    const cover = (v: number[]) => v.filter((u) => u > 0.05 && u < 0.95).length / v.length
    return {
      all: [...a, ...b],
      a,
      b,
      coverAll: cover([...a, ...b]),
      coverA: cover(a),
      coverB: cover(b),
    }
  }, [sA, sB, recal])

  const t = useTokens()
  const panel = useCallback(
    (label: string, name: string, v: number[], colour: string) => (fig: Figure) =>
      cartesian(
        [
          histogram(v, { bins: BINS, range: [0, 1], density: true, name, colour, opacity: 0.85 }),
          referenceLines({ y: [{ value: 1, label: 'uniform' }] }, { colour: t.muted, dash: 'dashed' }),
        ],
        { figure: fig, x: { label, limits: [0, 1] }, y: { label: 'density', limits: [0, 4] } },
      ),
    [t],
  )
  const buildAll = useMemo(() => panel('PIT, all cases', 'all cases', r.all, t.tab0), [panel, r.all, t])
  const buildA = useMemo(() => panel('PIT, prediction A', 'prediction A', r.a, t.tab1), [panel, r.a, t])
  const buildB = useMemo(() => panel('PIT, prediction B', 'prediction B', r.b, t.tab2), [panel, r.b, t])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Calibrated overall, miscalibrated for each prediction"
      caption="Two kinds of case have noise standard deviations 0.5 and 1.5. The model predicts a Gaussian with standard deviation s_A for the first kind and s_B for the second; at the defaults it has them swapped. Each panel is a PIT histogram, flat when calibrated. With global quantile recalibration switched on, the pooled histogram is flat, yet the histograms for each predicted distribution are not: quantile calibration holds, distribution calibration fails. Set s_A = 0.5 and s_B = 1.5 to make the model distribution-calibrated."
      controls={
        <>
          <NumberField
            label="predicted sd, first kind (true 0.5)"
            value={sA}
            onChange={(v) => set({ sA: v })}
            min={0.3}
            max={2}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="predicted sd, second kind (true 1.5)"
            value={sB}
            onChange={(v) => set({ sB: v })}
            min={0.3}
            max={2}
            step={0.05}
            slider={false}
          />
          <Toggle label="global quantile recalibration" value={recal} onChange={(v) => set({ recal: v })} />
        </>
      }
      readouts={[
        { label: '90% interval coverage, all', value: formatNumber(r.coverAll) },
        { label: 'given prediction A', value: formatNumber(r.coverA) },
        { label: 'given prediction B', value: formatNumber(r.coverB) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1} build={buildAll} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1} build={buildA} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1} build={buildB} />
      </div>
    </FigureFrame>
  )
}
