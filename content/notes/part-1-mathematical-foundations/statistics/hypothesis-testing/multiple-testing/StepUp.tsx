import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useParams,
  useTokens,
} from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtr } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

type Test = { p: number; effect: boolean }

const Q_MIN = 0.005
const Q_MAX = 0.5
const Q_STEP = 0.005

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** A lower limit of a log axis, a power of ten that falls with the data and never rises. */
function useHeldFloor(lowest: number): number {
  const floor = 10 ** Math.floor(Math.log10(Math.max(lowest, 1e-12)))
  const [held, setHeld] = useState(floor)
  if (floor < held) setHeld(floor)
  return Math.min(held, floor)
}

/**
 * m one-sided z-tests: a share of them have a real effect (z ~ N(shift, 1)), the rest are true nulls (z ~ N(0, 1)).
 * Sorted p-values are compared with the Benjamini–Hochberg line q·i/m and the Bonferroni threshold q/m.
 */
export function StepUp() {
  const tokens = useTokens()
  const { values, set } = useParams({ q: 0.1, m: 200, share: 0.2, shift: 3, seed: 1 })

  const tests = useMemo((): Test[] => {
    const r = new Generator(keyFromPath(0, values.seed))
    const effects = Math.round(values.share * values.m)
    return Array.from({ length: values.m }, (_, i) => {
      const effect = i < effects
      const z = (effect ? values.shift : 0) + item(r.normal([]))
      return { p: Math.max(1 - item(ndtr(z)), 1e-12), effect }
    }).sort((a, b) => a.p - b.p)
  }, [values.m, values.share, values.shift, values.seed])

  const result = useMemo(() => {
    // Benjamini–Hochberg: reject the k smallest, where k is the largest rank with p₍ₖ₎ ≤ q·k/m.
    let k = 0
    tests.forEach((t, i) => {
      if (t.p <= (values.q * (i + 1)) / values.m) k = i + 1
    })
    const bhFalse = tests.slice(0, k).filter((t) => !t.effect).length
    const bonf = tests.filter((t) => t.p <= values.q / values.m)
    const ranks = tests.map((_, i) => i + 1)
    const pick = (effect: boolean) => ({
      x: ranks.filter((_, i) => tests[i]?.effect === effect),
      y: tests.filter((t) => t.effect === effect).map((t) => t.p),
    })
    return {
      nulls: pick(false),
      reals: pick(true),
      ranks,
      bh: ranks.map((i) => (values.q * i) / values.m),
      k,
      bhFalse,
      bonfCount: bonf.length,
      bonfFalse: bonf.filter((t) => !t.effect).length,
      lowest: Math.min(tests[0]?.p ?? 1, Q_MIN / values.m),
    }
  }, [tests, values.q, values.m])

  const fdp = result.k ? result.bhFalse / result.k : 0

  const xRange = useHeldRange(niceRange(padRange([1, values.m], 0.04)))
  const yFloor = useHeldFloor(result.lowest)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            [
              { name: 'true null', ...result.nulls, colour: tokens.tab0, size: 5 },
              { name: 'real effect', ...result.reals, colour: tokens.tab1, size: 5 },
            ].filter((s) => s.x.length > 0),
          ),
          lines([
            { name: 'BH line q·i/m', x: result.ranks, y: result.bh, colour: tokens.tab2 },
            {
              name: 'Bonferroni q/m',
              x: [1, values.m],
              y: [values.q / values.m, values.q / values.m],
              colour: tokens.tab3,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'rank i', limits: xRange },
          y: { label: 'p-value', scale: 'log', limits: [yFloor, 1] },
        },
      ),
    [result, values.m, values.q, xRange, yFloor, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Benjamini–Hochberg on sorted p-values"
      caption="The m p-values are sorted and plotted against their rank on a log scale. Benjamini–Hochberg rejects every test up to the last one below the line q·i/m. Bonferroni rejects only those below q/m. Drag the end of the BH line, or use the q slider, to change the target false discovery rate."
      controls={
        <>
          <NumberField
            label="target level q"
            value={values.q}
            onChange={(v) => set({ q: v })}
            min={Q_MIN}
            max={Q_MAX}
            step={Q_STEP}
          />
          <NumberField
            label="tests m"
            value={values.m}
            onChange={(v) => set({ m: v })}
            min={20}
            max={1000}
            step={10}
            integer
          />
          <NumberField
            label="share with a real effect"
            value={values.share}
            onChange={(v) => set({ share: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="effect size (z shift)"
            value={values.shift}
            onChange={(v) => set({ shift: v })}
            min={0}
            max={5}
            step={0.1}
          />
          <SeedInput value={values.seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'BH rejections', value: `${result.k} (${result.bhFalse} false)` },
        { label: 'false discovery proportion', value: `${(100 * fdp).toFixed(1)}%` },
        { label: 'Bonferroni rejections', value: `${result.bonfCount} (${result.bonfFalse} false)` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={[[values.m, values.q]]}
            constrain={chain(alongAxis('y', values.m), inBox([1, values.m], [Q_MIN, Q_MAX]))}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ q: Number((Math.round(p[1] / Q_STEP) * Q_STEP).toFixed(3)) })
            }}
            colour={tokens.tab2}
            labels={['q']}
          />
        }
      />
    </FigureFrame>
  )
}
