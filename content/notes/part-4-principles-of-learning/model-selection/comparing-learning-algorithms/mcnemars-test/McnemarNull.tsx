import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial } from 'omai-engine/dists'
import { mcnemar } from 'omai-engine/stats/tests'
import { toFlat } from 'omai-engine/tensor'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const BAR = 0.4

/**
 * McNemar's test from its two discordant counts: the binomial null law of b given b + c, the outcomes at least as
 * extreme as the observed one, and the exact and χ² p-values.
 */
export function McnemarNull() {
  const t = useTokens()
  const [b, setB] = useState(14)
  const [c, setC] = useState(5)
  const view = useMemo(() => {
    const m = b + c
    const table = [
      [0, b],
      [c, 0],
    ]
    const exact = mcnemar(table)
    if (m === 0) return { m, exact, corrected: NaN, plain: NaN, ks: [], probs: [], extreme: [] as boolean[] }
    const corrected = mcnemar(table, { exact: false }).pValue
    const plain = mcnemar(table, { exact: false, correction: false }).pValue
    const ks = Array.from({ length: m + 1 }, (_, k) => k)
    // The null law of b given b + c: Binomial(b + c, 1/2).
    const probs = toFlat(binomial(m, 0.5).prob(ks))
    const observed = probs[b]
    const extreme = probs.map((p) => p <= observed * (1 + 1e-9))
    return { m, exact, corrected, plain, ks, probs, extreme }
  }, [b, c])
  const build = useCallback(
    (fig: Figure) => {
      const tail = view.ks.filter((k) => view.extreme[k])
      const body = view.ks.filter((k) => !view.extreme[k])
      const bars = (ks: number[], name: string, colour: string, opacity: number) =>
        ks.length === 0
          ? []
          : [
              histogram(ks, {
                bins: ks.flatMap((k) => [k - BAR, k + BAR]),
                weights: ks.map((k) => view.probs[k]),
                name,
                colour,
                opacity,
              }),
            ]
      const top = Math.max(...Array.from(view.probs), 0.1)
      return cartesian(
        [
          ...bars(body, 'less extreme than b', t.muted, 0.7),
          ...bars(tail, 'as or more extreme (p-value)', t.tab1, 0.85),
          ...(view.m > 0
            ? [referenceLines({ x: [{ value: b, label: 'observed b' }] }, { colour: t.fg, dash: 'solid' })]
            : []),
        ],
        {
          figure: fig,
          x: {
            label: 'b, the discordant cases A gets right',
            limits: [-0.5, Math.max(view.m, 1) + 0.5],
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: 'probability under H₀', limits: [0, top * 1.05] },
        },
      )
    },
    [view, b, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="McNemar's test reads b against a fair coin"
      caption="Only the b + c cases on which the classifiers disagree carry information. Under the null hypothesis of equal accuracy each disagreement is a fair coin, so b follows Binomial(b + c, 1/2). The highlighted bars are the outcomes no more probable than the observed b; their total is the exact two-sided p-value. The χ² form approximates the same tail with (|b − c| − 1)²/(b + c) on one degree of freedom. The number of cases both classifiers get right or both get wrong does not enter."
      controls={
        <>
          <NumberField
            label="b: only A correct"
            value={b}
            onChange={setB}
            min={0}
            max={80}
            integer
            ladder={[5, 14, 30]}
            slider={false}
          />
          <NumberField
            label="c: only B correct"
            value={c}
            onChange={setC}
            min={0}
            max={80}
            integer
            ladder={[5, 10, 20]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'p-value, exact binomial', value: fmt(view.exact.pValue) },
        { label: 'p-value, χ² continuity-corrected', value: fmt(view.corrected) },
        { label: 'p-value, χ² uncorrected', value: fmt(view.plain) },
        { label: 'b / (b + c)', value: fmt(view.m > 0 ? b / view.m : NaN) },
        { label: 'discordant cases b + c', value: String(view.m) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
