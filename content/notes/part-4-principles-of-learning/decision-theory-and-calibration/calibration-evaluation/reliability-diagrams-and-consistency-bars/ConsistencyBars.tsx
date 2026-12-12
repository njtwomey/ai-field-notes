import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))
const RESAMPLES = 300

type Binning = 'width' | 'mass'
const BINNINGS: { value: Binning; label: string }[] = [
  { value: 'width', label: 'equal width' },
  { value: 'mass', label: 'equal mass' },
]

/**
 * A reliability diagram with Bröcker and Smith's consistency bars. True probabilities are σ(z), z ~ N(0, 1.5²); the
 * model reports σ(k z). For each bin, labels are resampled from the model's own predictions 300 times; the 5–95%
 * range of the resulting observed frequencies is the bar. Points outside their bar are evidence of miscalibration.
 */
export function ConsistencyBars() {
  const { values: state, set } = useParams({ k: 1.4, n: 500, bins: 10, binning: 'width' as Binning })

  const r = useMemo(() => {
    const g = new Generator(4)
    const p: number[] = []
    const y: number[] = []
    for (let i = 0; i < state.n; i++) {
      const z = 1.5 * item(g.normal([]))
      y.push(item(g.uniform([])) < sigmoid(z) ? 1 : 0)
      p.push(sigmoid(state.k * z))
    }
    const m = state.bins
    // Bin membership: equal-width bins on [0, 1], or equal-mass bins by rank.
    const order = p.map((_, i) => i).sort((a, b) => p[a] - p[b])
    const bin = new Array<number>(p.length)
    order.forEach((i, rank) => {
      bin[i] = state.binning === 'width' ? Math.min(m - 1, Math.floor(p[i] * m)) : Math.floor((rank * m) / p.length)
    })
    const members: number[][] = Array.from({ length: m }, () => [])
    bin.forEach((b, i) => members[b].push(i))
    const h = new Generator(9)
    const out = members
      .filter((idx) => idx.length > 0)
      .map((idx) => {
        const meanP = idx.reduce((a, i) => a + p[i], 0) / idx.length
        const freq = idx.reduce((a, i) => a + y[i], 0) / idx.length
        const sims: number[] = []
        for (let rep = 0; rep < RESAMPLES; rep++) {
          let c = 0
          for (const i of idx) if (item(h.uniform([])) < p[i]) c++
          sims.push(c / idx.length)
        }
        sims.sort((a, b) => a - b)
        const lo = sims[Math.floor(0.05 * RESAMPLES)]
        const hi = sims[Math.floor(0.95 * RESAMPLES) - 1]
        return { meanP, freq, lo, hi, count: idx.length, outside: freq < lo || freq > hi }
      })
    return out
  }, [state.k, state.n, state.bins, state.binning])

  // The consistency bars, one thin vertical line per bin, joined into one curve with NaN breaks.
  const bars = {
    x: r.flatMap((b) => [b.meanP, b.meanP, Number.NaN]),
    y: r.flatMap((b) => [b.lo, b.hi, Number.NaN]),
  }
  const outside = r.filter((b) => b.outside).length

  const inside = r.filter((b) => !b.outside)
  const out = r.filter((b) => b.outside)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'perfect calibration',
              x: [0, 1],
              y: [0, 1],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'inside bar', x: inside.map((b) => b.meanP), y: inside.map((b) => b.freq), colour: t.tab0 },
            { name: 'outside bar', x: out.map((b) => b.meanP), y: out.map((b) => b.freq), colour: t.tab1 },
          ]),
          lines([{ x: bars.x, y: bars.y, colour: t.muted, width: 1, opacity: 0.7 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'mean predicted probability in bin', limits: [0, 1] },
          y: { label: 'observed frequency', limits: [0, 1] },
        },
      ),
    [inside, out, bars, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reliability diagram with consistency bars"
      caption="Dots are observed frequencies of positives in each bin, placed at the bin's mean prediction. Each vertical bar is the 5–95% range of observed frequencies you would see if the model were exactly calibrated, from resampling the labels 300 times from the model's own predictions. At sharpness k = 1 the model is calibrated and about one bin in ten falls outside its bar by chance. Raise k to make it overconfident, or lower the number of cases to see how wide the bars become."
      controls={
        <>
          <NumberField
            label="model sharpness k"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={0.4}
            max={2.5}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="cases"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={5000}
            step={100}
            integer
            slider={false}
          />
          <NumberField
            label="bins"
            value={state.bins}
            onChange={(v) => set({ bins: v })}
            min={3}
            max={20}
            step={1}
            integer
            slider={false}
          />
          <Choice label="binning" value={state.binning} options={BINNINGS} onChange={(v) => set({ binning: v })} />
        </>
      }
      readouts={[
        { label: 'bins outside their bar', value: `${outside} of ${r.length}` },
        { label: 'smallest bin', value: Math.min(...r.map((b) => b.count)) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
