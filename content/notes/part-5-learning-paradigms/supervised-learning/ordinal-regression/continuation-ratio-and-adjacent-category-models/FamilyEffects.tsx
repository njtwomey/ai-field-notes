import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { FAMILY_LABELS, fitTable, levelEffects, type Family } from '../_shared/groupedTable'

type Preset = 'stages' | 'cumulative' | 'adjacent'
const PRESETS: Record<Preset, { label: string; counts: number[][] }> = {
  stages: {
    label: 'continuation ratio exact',
    counts: [
      [20, 15, 5],
      [10, 15, 15],
    ],
  },
  cumulative: {
    label: 'cumulative logit exact',
    counts: [
      [10, 20, 10],
      [4, 16, 20],
    ],
  },
  adjacent: {
    label: 'adjacent category exact',
    counts: [
      [10, 20, 10],
      [5, 20, 20],
    ],
  },
}
const PRESET_OPTIONS = (Object.keys(PRESETS) as Preset[]).map((value) => ({ value, label: PRESETS[value].label }))
const FAMILIES: Family[] = ['cumulative', 'continuation', 'adjacent']
const FAMILY_OPTIONS = FAMILIES.map((value) => ({ value, label: FAMILY_LABELS[value] }))
const CELLS = ['a1', 'a2', 'a3', 'b1', 'b2', 'b3'] as const
type Cell = (typeof CELLS)[number]
const cellsOf = (counts: number[][]) =>
  Object.fromEntries(CELLS.map((c, i) => [c, counts[Math.floor(i / 3)][i % 3]])) as Record<Cell, number>

/**
 * One binary covariate and three ordered classes: a 2 × 3 table of counts. Each single-score family is fitted to the
 * table, and each family's own binary comparisons are read off it level by level. The family whose level-wise effects
 * are equal fits the table exactly.
 */
export function FamilyEffects() {
  const t = useTokens()
  const { values: v, set } = useParams({
    preset: 'stages' as Preset,
    ...cellsOf(PRESETS.stages.counts),
    scale: 1,
    family: 'continuation' as Family,
  })
  const colours: Record<Family, string> = { cumulative: t.tab0, continuation: t.tab1, adjacent: t.tab2 }

  const counts = useMemo(
    () =>
      [
        [v.a1, v.a2, v.a3],
        [v.b1, v.b2, v.b3],
      ].map((row) => row.map((c) => c * v.scale)),
    [v.a1, v.a2, v.a3, v.b1, v.b2, v.b3, v.scale],
  )
  const fits = useMemo(() => FAMILIES.map((f) => fitTable(counts, f)), [counts])
  const effects = useMemo(() => FAMILIES.map((f) => levelEffects(counts, f)), [counts])
  const shown = fits[FAMILIES.indexOf(v.family)]

  const buildEffects = useCallback(
    (fig: Figure) => {
      const observed: Curve[] = FAMILIES.map((f, i) => ({
        name: FAMILY_LABELS[f],
        x: [1, 2],
        y: effects[i],
        colour: colours[f],
        markers: true,
      }))
      const fitted: Curve[] = FAMILIES.map((f, i) => ({
        x: [0.8, 2.2],
        y: [fits[i].w, fits[i].w],
        colour: colours[f],
        width: 1,
        dash: 'dashed',
      }))
      return cartesian([lines([...observed, ...fitted])], {
        figure: fig,
        x: { label: 'level k', limits: [0.8, 2.2], ticks: { interval: 1 } },
        y: { label: 'effect of x on the level-k comparison' },
      })
    },
    [effects, fits, colours],
  )

  const buildProbs = useCallback(
    (fig: Figure) => {
      const total = counts.map((row) => row.reduce((a, b) => a + b, 0))
      const bar = (g: number, k: number) => {
        const x = k + 1 + (g === 0 ? -0.2 : 0.2)
        const h = counts[g][k] / total[g]
        return {
          name: `x = ${g} observed`,
          colour: g === 0 ? t.tab3 : t.tab4,
          opacity: 0.85,
          edges: false,
          points: [
            [x - 0.18, 0],
            [x + 0.18, 0],
            [x + 0.18, h],
            [x - 0.18, h],
          ] as [number, number][],
        }
      }
      const bars = [0, 1].flatMap((g) => [0, 1, 2].map((k) => bar(g, k)))
      const xs = [0, 1].flatMap((g) => [0, 1, 2].map((k) => k + 1 + (g === 0 ? -0.2 : 0.2)))
      const ys = [0, 1].flatMap((g) => shown.fitted[g])
      return cartesian(
        [
          polygons(bars),
          points([
            { name: `fitted, ${FAMILY_LABELS[v.family]}`, x: xs, y: ys, colour: t.fg, symbol: 'diamond', size: 11 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'class', limits: [0.5, 3.5], ticks: { interval: 1 } },
          y: { label: 'proportion', limits: [0, 1] },
        },
      )
    },
    [counts, shown, v.family, t],
  )

  const cellField = (cell: Cell, label: string) => (
    <NumberField
      key={cell}
      label={label}
      value={v[cell]}
      onChange={(c) => set({ [cell]: c } as Partial<Record<Cell, number>>)}
      min={1}
      max={999}
      step={1}
      integer
      slider={false}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which binary comparison has a constant effect"
      caption={
        <MathText text="A binary covariate $x \in \set{0, 1}$ and three ordered classes, given as a table of counts. Left: the observed effect of $x$ on each family's level-$k$ comparison, on the scale of that family's slope $w$ (solid), and the shared slope fitted by maximum likelihood (dashed). A family fits the table exactly when its two level effects are equal. Right: the observed class proportions of each group and the fitted probabilities of the chosen family (diamonds). The presets are tables on which one family fits exactly; the counts can be edited, and the multiplier scales every count, which multiplies each deviance and leaves the effects unchanged." />
      }
      controls={
        <>
          <Select
            label="table"
            value={v.preset}
            options={PRESET_OPTIONS}
            onChange={(p) => set({ preset: p, ...cellsOf(PRESETS[p].counts) })}
          />
          <Choice
            label="fitted family"
            value={v.family}
            options={FAMILY_OPTIONS}
            onChange={(f) => set({ family: f })}
          />
          {cellField('a1', 'x = 0, class 1')}
          {cellField('a2', 'x = 0, class 2')}
          {cellField('a3', 'x = 0, class 3')}
          {cellField('b1', 'x = 1, class 1')}
          {cellField('b2', 'x = 1, class 2')}
          {cellField('b3', 'x = 1, class 3')}
          <NumberField
            label="counts ×"
            value={v.scale}
            onChange={(s) => set({ scale: s })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 4, 10, 25]}
          />
        </>
      }
      readouts={fits.flatMap((f) => [
        { label: `${FAMILY_LABELS[f.family]}: w`, value: formatNumber(f.w) },
        {
          label: `${FAMILY_LABELS[f.family]}: deviance (p)`,
          value: `${formatNumber(f.deviance)} (${formatNumber(f.pValue)})`,
        },
      ])}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div
          role="img"
          aria-label="Level-wise effects of x for three ordinal families, with their fitted shared slopes"
        >
          <ResponsiveChart aspect={360 / 280} build={buildEffects} />
        </div>
        <div
          role="img"
          aria-label="Observed class proportions of each group and the fitted probabilities of one family"
        >
          <ResponsiveChart aspect={360 / 280} build={buildProbs} />
        </div>
      </div>
    </FigureFrame>
  )
}
