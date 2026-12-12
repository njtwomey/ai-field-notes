import { useCallback, useMemo } from 'react'
import { precisionRecallDensityCoverage } from 'omai-engine/metrics'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const N = 150
const RANGE: [number, number] = [-5, 5]

/**
 * Improved precision and recall (Kynkäänniemi et al. 2019): each set's support is estimated as the union of balls
 * reaching each sample's k-th nearest neighbour. Precision is the share of generated samples inside the real support;
 * recall is the share of real samples inside the generated support.
 */
export function ManifoldPrecisionRecall() {
  const tk = useTokens()
  const { values, set } = useParams({ shift: 0.5, spread: 0.7, outliers: 0, k: 3 })
  const { shift, spread, outliers, k } = values

  const r = useMemo(() => {
    const g = new Generator(11)
    const real: Vec[] = Array.from({ length: N }, () => [item(g.normal([])), item(g.normal([]))])
    const gen: Vec[] = Array.from({ length: N }, () => [
      shift + spread * item(g.normal([])),
      spread * item(g.normal([])),
    ])
    for (let i = 0; i < outliers; i++) gen[i] = [8 * item(g.uniform([])) - 4, 8 * item(g.uniform([])) - 4]
    const { precision, recall } = precisionRecallDensityCoverage(real, gen, { nearestK: k })
    return { real, gen, precision, recall }
  }, [shift, spread, outliers, k])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'real', x: r.real.map((v) => v[0]), y: r.real.map((v) => v[1]), colour: tk.tab0 },
            { name: 'generated', x: r.gen.map((v) => v[0]), y: r.gen.map((v) => v[1]), colour: tk.tab1 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { limits: RANGE }, y: { limits: RANGE } },
      ),
    [r, tk],
  )

  const intField = (label: string, value: number, max: number, min: number, onChange: (v: number) => void) => (
    <NumberField
      label={label}
      value={value}
      onChange={onChange}
      min={min}
      max={max}
      step={1}
      integer
      slider={false}
      format={(v) => String(v)}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Precision and recall for a generator"
      caption="Real samples come from a standard Gaussian; generated samples from a shifted Gaussian with adjustable spread, plus optional uniformly scattered outliers. Precision measures fidelity (generated samples that look real); recall measures diversity (how much of the real distribution the generator covers). Shrinking the spread keeps precision high but lowers recall, like mode collapse. Adding a few outliers lowers precision but can raise recall, because each outlier's large ball covers real samples far from any typical generated point."
      controls={
        <>
          <NumberField
            label="generated shift"
            value={shift}
            onChange={(v) => set({ shift: v })}
            min={0}
            max={3}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="generated spread"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0.2}
            max={1.8}
            step={0.05}
            slider={false}
          />
          {intField('generated outliers', outliers, 20, 0, (v) => set({ outliers: v }))}
          {intField('neighbours k', k, 10, 1, (v) => set({ k: v }))}
        </>
      }
      readouts={[
        { label: 'precision', value: formatNumber(r.precision) },
        { label: 'recall', value: formatNumber(r.recall) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
