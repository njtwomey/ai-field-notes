import { type ReactNode, useCallback, useMemo, useState } from 'react'
import { cartesian, lines, type PointSet, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Readouts,
  type ReadoutItem,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { subgroupQuality } from 'omai-engine/patterns'
import { redundancyFilter } from 'omai-engine/search'
import {
  coverPositives,
  coverSize,
  type Description,
  descriptionKey,
  formatDescription,
  selectorLanguage,
  subgroupOf,
  topSubgroups,
} from '../_shared/subgroup-language'

const N_ROWS = 800
const K = 5

/** The planted subgroup, `age ≥ 50 ∧ smoker = yes`. */
const PLANTED_MAIN: Description = [
  { attribute: 'age', op: '≥', value: 50 },
  { attribute: 'smoker', op: '=', value: 'yes' },
]

/** The level of a uniform draw u among `values` with the given shares (equal shares by default). */
function pick<T>(u: number, values: readonly T[], shares?: readonly number[]): T {
  let cum = 0
  for (let k = 0; k < values.length; k++) {
    cum += shares ? shares[k] : 1 / values.length
    if (u < cum) return values[k]
  }
  return values[values.length - 1]
}
const round1 = (v: number) => Math.round(v * 10) / 10

/**
 * A population of n people: age (18 to 85 in whole years), smoker (30% yes), sex and region (equally likely),
 * exercise (none, weekly, daily in shares 0.3, 0.4, 0.3), BMI N(27, 4²) and income skewed over 15 to 100, all
 * independent. The outcome rate is 0.7 inside `age ≥ 50 ∧ smoker = yes`, 0.45 inside `region = north ∧ exercise =
 * none` (the larger where both hold) and 0.2 elsewhere; the cost is N(1000, 250²), rounded, raised by 375 inside the
 * first. Drawn with omai's seeded generator.
 */
function plantedPopulation(n: number, seed: number) {
  const draw = (part: string) => new Generator(keyFromPath(0, 'subgroups', seed, part))
  const u = toFlat(draw('attributes').uniform([7 * n]))
  const z = toFlat(draw('noise').normal([2 * n]))
  const v = toFlat(draw('outcome').uniform([n]))
  const idx = Array.from({ length: n }, (_, i) => i)
  const age = idx.map((i) => 18 + Math.floor(68 * u[i]))
  const smoker = idx.map((i) => (u[n + i] < 0.3 ? 'yes' : 'no'))
  const sex = idx.map((i) => (u[2 * n + i] < 0.5 ? 'female' : 'male'))
  const region = idx.map((i) => pick(u[3 * n + i], ['north', 'south', 'east', 'west']))
  const exercise = idx.map((i) => pick(u[4 * n + i], ['none', 'weekly', 'daily'], [0.3, 0.4, 0.3]))
  const bmi = idx.map((i) => round1(27 + 4 * z[i]))
  const income = idx.map((i) => round1(15 + 85 * u[5 * n + i] ** 1.5))
  const main = idx.map((i) => age[i] >= 50 && smoker[i] === 'yes')
  const second = idx.map((i) => region[i] === 'north' && exercise[i] === 'none')
  const outcome: number[] = idx.map((i) => (v[i] < Math.max(main[i] ? 0.7 : 0.2, second[i] ? 0.45 : 0.2) ? 1 : 0))
  const cost = idx.map((i) => Math.round(1000 + 250 * z[n + i] + (main[i] ? 375 : 0)))
  return { table: { age, smoker, sex, region, exercise, bmi, income, outcome, cost } }
}

/** The Klösgen quality $(n/N)^a (p - p_0)$ of a subgroup of n rows, tp of them positive, among N rows with P positive. */
const klosgen = (a: number, N: number, P: number) => {
  const q = subgroupQuality('klosgen', a)
  return (n: number, tp: number) => (n > 0 ? q({ size: n, positives: tp, total: N, totalPositives: P }) : -Infinity)
}

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/**
 * Subgroup discovery on a population with a planted subgroup: every description of up to `depth` selectors placed by
 * its size and outcome rate, the isometrics of the Klösgen quality, the top subgroups found by exhaustive search, and
 * a draggable hypothetical subgroup.
 */
export function SubgroupSpace() {
  const tokens = useTokens()
  const { values, set } = useParams({ a: 1, depth: 2, bins: 4, minSupport: 10, diverse: false as boolean, seed: 1 })
  const { a, depth, bins, minSupport, diverse, seed } = values

  const data = useMemo(() => plantedPopulation(N_ROWS, seed), [seed])
  const outcome = data.table.outcome
  const N = outcome.length
  const P = outcome.reduce((s, v) => s + v, 0)
  const p0 = P / N
  const language = useMemo(() => selectorLanguage(data.table, { exclude: ['outcome', 'cost'], bins }), [data, bins])

  const cloud = useMemo(() => {
    const out: { d: Description; n: number; tp: number }[] = []
    const visit = (d: Description) => {
      for (const r of language.refinements(d)) {
        const c = language.cover(r)
        const n = coverSize(c)
        if (n < minSupport) continue
        out.push({ d: r, n, tp: coverPositives(c, outcome) })
        if (r.length < depth) visit(r)
      }
    }
    visit([])
    return out
  }, [language, outcome, depth, minSupport])

  const top = useMemo(() => {
    const found = topSubgroups(language, outcome, { a, k: diverse ? 4 * K : K, maxDepth: depth, minSupport })
    if (!diverse) return found
    // Greedy: keep a subgroup unless its rows overlap a better kept one with Jaccard similarity 0.5 or more.
    const scored = found.map((g) => ({
      pattern: g,
      quality: g.quality,
      depth: g.description.length,
      coverage: g.cover,
    }))
    return redundancyFilter(scored, { maxSimilarity: 0.5, k: K }).map((s) => s.pattern)
  }, [language, outcome, a, depth, minSupport, diverse])

  const planted = useMemo(() => {
    const g = subgroupOf(language, outcome, a, language.canonical(PLANTED_MAIN))
    const quality = klosgen(a, N, P)
    const better = cloud.filter((c) => quality(c.n, c.tp) > g.quality).length
    return { g, tp: g.positives, rank: better + 1 }
  }, [language, outcome, cloud, N, P, a])

  const [probe, setProbe] = useState<[number, number] | null>(null)
  const at: [number, number] = probe ?? [200, 0.5]
  const probeQ = (aa: number) => klosgen(aa, N, P)(at[0], at[0] * at[1])

  const isometrics = useMemo(() => {
    const levels = top.map((g) => g.quality).filter((q) => q > 0)
    const xs = Array.from({ length: 120 }, (_, i) => Math.max(1, (N * (i + 1)) / 120))
    return levels.slice(0, 3).map((q) => ({
      q,
      x: xs,
      y: xs.map((n) => {
        const p = p0 + q / Math.pow(n / N, a)
        return p <= 1 ? p : NaN
      }),
    }))
  }, [top, N, p0, a])

  const build = useCallback(
    (fig: Figure) => {
      const topKeys = new Set(top.map((g) => g.key))
      const rest = cloud.filter((c) => !topKeys.has(descriptionKey(c.d)))
      const iso = { x: [] as number[], y: [] as number[] }
      isometrics.forEach((c, k) => {
        if (k > 0) {
          iso.x.push(Number.NaN)
          iso.y.push(Number.NaN)
        }
        iso.x.push(...c.x)
        iso.y.push(...c.y)
      })
      const sets: PointSet[] = [
        ...(rest.length > 0
          ? [
              {
                name: 'descriptions',
                x: rest.map((c) => c.n),
                y: rest.map((c) => c.tp / c.n),
                colour: tokens.muted,
                size: 4,
              },
            ]
          : []),
        ...(top.length > 0
          ? [
              {
                name: 'top subgroups',
                x: top.map((g) => g.size),
                y: top.map((g) => g.positives / g.size),
                labels: top.map((_, k) => String(k + 1)),
                colour: tokens.tab0,
                size: 10,
              },
            ]
          : []),
        {
          name: 'planted subgroup',
          x: [planted.g.size],
          y: [planted.tp / planted.g.size],
          labels: ['planted'],
          colour: tokens.tab1,
          symbol: 'triangle',
          size: 11,
        },
      ]
      return cartesian(
        [
          lines([
            { name: 'overall rate p₀', x: [0, N], y: [p0, p0], colour: tokens.muted, dash: 'dashed' },
            ...(iso.x.length > 0 ? [{ ...iso, colour: tokens.muted, width: 1 }] : []),
          ]),
          points(sets),
        ],
        {
          figure: fig,
          x: { label: 'subgroup size n (rows)', limits: [0, N] },
          y: { label: 'outcome rate in the subgroup', limits: [0, 1] },
        },
      )
    },
    [top, cloud, isometrics, planted, N, p0, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subgroup discovery: size against unusualness"
      caption={`A population of ${N} people with age, smoking, sex, region, exercise, BMI and income; the outcome rate is ${formatNumber(p0)} overall and was planted at 0.7 among smokers aged 50 or more. Each grey point is a description of up to ${depth} selectors (age and the numeric attributes cut into ${bins} equal-frequency intervals), placed by the rows it covers and the outcome rate among them. The quality is the Klösgen family (n/N)^a (p − p₀): a = 0 ranks by the rise in rate alone, a = 1/2 by the binomial test statistic, a = 1 by weighted relative accuracy. The curves are isometrics through the best qualities, and the coloured points are the top ${K} found by exhaustive search. Raising a moves the isometrics so that larger subgroups win; lowering it rewards small, pure ones. The dashed line is the overall rate. Drag the ink point to read the quality of any size and rate.`}
      controls={
        <>
          <NumberField
            label="size exponent a"
            value={a}
            onChange={(v) => set({ a: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.5, 1]}
          />
          <NumberField
            label="selectors per description at most"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={3}
            integer
          />
          <NumberField
            label="intervals per numeric attribute"
            value={bins}
            onChange={(v) => set({ bins: v })}
            min={2}
            max={8}
            integer
            ladder={[3, 4, 6]}
          />
          <NumberField
            label="smallest subgroup (rows)"
            value={minSupport}
            onChange={(v) => set({ minSupport: v })}
            min={1}
            max={100}
            integer
            ladder={[5, 10, 40]}
          />
          <Toggle
            label="drop subgroups whose rows overlap a better one"
            value={diverse}
            onChange={(v) => set({ diverse: v })}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.4}
          build={build}
          overlay={
            <DraggablePoints
              points={[at]}
              labels={['probe']}
              colour={tokens.fg}
              constrain={inBox([1, N], [0, 1])}
              onChange={(pts) => {
                const q = pts[0]
                if (q) setProbe([Math.min(N, Math.max(1, q[0])), Math.min(1, Math.max(0, q[1]))])
              }}
            />
          }
        />
        <ReadoutGroups
          groups={[
            {
              title: `top ${K} at a = ${a}`,
              items: top.map((g, k) => ({
                label: `${k + 1}. ${formatDescription(g.description, 3)}`,
                value: `n = ${g.size}, rate ${formatNumber(g.positives / g.size)}, q = ${formatNumber(g.quality)}`,
              })),
            },
            {
              title: 'planted and probe',
              items: [
                {
                  label: 'age ≥ 50 ∧ smoker = yes (planted)',
                  value: `n = ${planted.g.size}, rate ${formatNumber(planted.tp / planted.g.size)}, q = ${formatNumber(planted.g.quality)}, rank ${planted.rank}`,
                },
                {
                  label: `probe n = ${Math.round(at[0])}, rate ${formatNumber(at[1])}`,
                  value: `q at a = 0, ½, 1: ${formatNumber(probeQ(0))}, ${formatNumber(probeQ(0.5))}, ${formatNumber(probeQ(1))}`,
                },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
