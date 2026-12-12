import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, type Curve, lines, type PointSet, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { ruleText, simplifyRule, thresholdConditions } from '../_shared/rule-conditions'
import { boxSegments, type Interval, moonRows, MOONS_X, MOONS_Y } from '../_shared/rule-figures'
import { applyRipper, ripper, type RipperStep } from '../_shared/ripper-trace'

const PHASE: Record<RipperStep['phase'], string> = {
  grow: 'grow on the growing set (FOIL gain)',
  prune: 'prune on the pruning set ((p − n)/(p + n))',
  accept: 'accept; covered rows leave play',
  reject: 'reject and stop',
  delete: 'delete a rule that lengthens the description',
  optimise: 'optimise: original, replacement or revision',
  done: 'final rule set',
}

const show = (r: readonly Interval[]) => ruleText(simplifyRule(r))

/** Box edges as one curve, each segment ended by a NaN break. */
function segmentCurve(segs: readonly { from: readonly [number, number]; to: readonly [number, number] }[]) {
  const x: number[] = []
  const y: number[] = []
  for (const s of segs) {
    x.push(s.from[0], s.to[0], Number.NaN)
    y.push(s.from[1], s.to[1], Number.NaN)
  }
  return { x, y }
}

/** RIPPER on noisy two moons: growing, pruning, the description-length stop and the optimisation pass, stepped. */
export function RipperPhases() {
  const tokens = useTokens()
  const { values, set } = useParams({ noise: 0.3, optimisations: 1, growShare: 0.67, seed: 1 })
  const { noise, optimisations, growShare, seed } = values

  const train = useMemo(() => moonRows(`ripper-${seed}`, 300, noise), [seed, noise])
  const test = useMemo(() => moonRows(`ripper-test-${seed}`, 2000, noise), [seed, noise])
  const result = useMemo(
    () =>
      ripper(train.rows, train.y, thresholdConditions(train.rows, 8), keyFromPath(0, 'ripper-split', seed), {
        positive: 1,
        optimisations,
        growFraction: growShare,
      }),
    [train, optimisations, growShare, seed],
  )
  const testAccuracy = useMemo(() => {
    const p = applyRipper(result, test.rows)
    return p.reduce((a, v, i) => a + (v === test.y[i] ? 1 : 0), 0) / test.y.length
  }, [result, test])

  const settings = `${noise}/${optimisations}/${growShare}/${seed}`
  const steps = result.trace
  const playback = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const at = Math.min(playback.frame, steps.length - 1)
  const s = steps[at]

  // The rule set as it stands at this step: rules accepted and not since deleted or replaced.
  const ruleSet = useMemo(() => {
    let set: Interval[][] = []
    for (let k = 0; k <= at; k++) {
      const t = steps[k]
      if (t.phase === 'accept') set = [...set, t.conditions]
      if (t.phase === 'delete') set = set.filter((r) => r !== t.conditions)
      if (t.phase === 'optimise') {
        const chosen = t.chosen === 'original' ? t.original : t.chosen === 'replacement' ? t.replacement : t.revision
        set = set.map((r) => (r === t.original ? chosen : r))
      }
      if (t.phase === 'done') set = t.rules
    }
    return set
  }, [steps, at])
  const dl = useMemo(
    () =>
      steps.slice(0, at + 1).flatMap((t, k) => (t.phase === 'accept' || t.phase === 'delete' ? [{ k, dl: t.dl }] : [])),
    [steps, at],
  )

  const split = s && 'split' in s ? s.split : null
  const lastSplit = useMemo(() => {
    for (let k = at; k >= 0; k--) {
      const t = steps[k]
      if ('split' in t) return t.split
    }
    return null
  }, [steps, at])
  const membership = split ?? lastSplit

  const current: Interval[] | null =
    s?.phase === 'grow' || s?.phase === 'accept' || s?.phase === 'reject'
      ? s.conditions
      : s?.phase === 'prune'
        ? s.candidates[s.kept].conditions
        : s?.phase === 'optimise'
          ? s.chosen === 'original'
            ? s.original
            : s.chosen === 'replacement'
              ? s.replacement
              : s.revision
          : null

  const buildData = useCallback(
    (fig: Figure) => {
      const idx = (v: number) => train.y.map((_, i) => i).filter((i) => (membership ? membership[i] === v : v === 1))
      const growRows = idx(1)
      const pruneRows = idx(2)
      const outRows = membership ? idx(0) : []
      const byClass = (rows: number[], name: string, symbol: string): PointSet[] =>
        [0, 1].flatMap((c) => {
          const sel = rows.filter((i) => train.y[i] === c)
          return sel.length === 0
            ? []
            : [
                {
                  name: `${name}, class ${c}`,
                  x: sel.map((i) => train.x1[i]),
                  y: sel.map((i) => train.x2[i]),
                  colour: c === 1 ? tokens.tab1 : tokens.tab0,
                  symbol,
                  size: symbol === 'diamond' ? 8 : 6,
                },
              ]
        })
      const sets: PointSet[] = [
        ...(outRows.length > 0
          ? [
              {
                name: 'out of play',
                x: outRows.map((i) => train.x1[i]),
                y: outRows.map((i) => train.x2[i]),
                colour: tokens.muted,
                size: 4,
              },
            ]
          : []),
        ...byClass(growRows, 'growing set', 'circle'),
        ...byClass(pruneRows, 'pruning set', 'diamond'),
      ]
      const boxes: Curve[] = []
      if (ruleSet.length > 0)
        boxes.push({
          name: 'rules kept',
          ...segmentCurve(ruleSet.flatMap((r) => boxSegments(r, MOONS_X, MOONS_Y))),
          colour: tokens.muted,
          width: 1.2,
        })
      if (current && current.length > 0)
        boxes.push({
          name: 'current rule',
          ...segmentCurve(boxSegments(current, MOONS_X, MOONS_Y)),
          colour: tokens.fg,
          width: 2.5,
        })
      return cartesian([...(sets.length > 0 ? [points(sets)] : []), ...(boxes.length > 0 ? [lines(boxes)] : [])], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: MOONS_X },
        y: { label: 'x₂', limits: MOONS_Y },
      })
    },
    [train, membership, ruleSet, current, tokens],
  )
  const buildDl = useCallback(
    (fig: Figure) =>
      cartesian(
        dl.length > 0
          ? [
              lines([
                {
                  name: 'description length',
                  x: dl.map((d) => d.k),
                  y: dl.map((d) => d.dl),
                  colour: tokens.tab2,
                  markers: true,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'trace step', limits: [0, Math.max(1, steps.length - 1)] },
          y: { label: 'description length (bits)' },
        },
      ),
    [dl, steps.length, tokens],
  )

  if (!s) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="RIPPER: grow, prune, stop by description length"
      caption="RIPPER learning rules for class 1 (the inner moon) on 300 noisy two-moons points. For each rule the rows in play are split at random: circles are the growing set, diamonds the pruning set, grey points have left play. The rule grows on the growing set one threshold at a time, choosing the condition of largest FOIL gain, until it covers no class-0 growing point; then its final conditions are deleted while that raises (p − n)/(p + n) on the pruning set. The ink box is the rule at the current step and the grey boxes the rules kept so far. Right: the description length of the rule set and its errors after each accepted or deleted rule; RIPPER stops once it exceeds the smallest value by 64 bits or a pruned rule is wrong on half the pruning set, then deletes rules that lengthen the description, then runs k optimisation passes. Step through with the player; raise the noise to see rules grown deep and pruned back."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="moons noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.5}
              step={0.01}
            />
            <NumberField
              label="optimisation passes k"
              value={optimisations}
              onChange={(v) => set({ optimisations: v })}
              min={0}
              max={4}
              integer
              ladder={[0, 1, 2]}
            />
            <NumberField
              label="growing share"
              value={growShare}
              onChange={(v) => set({ growShare: v })}
              min={0.4}
              max={0.9}
              step={0.01}
              ladder={[0.5, 0.67, 0.8]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k + 1} of ${steps.length}`} />
        </div>
      }
      readouts={[
        { label: 'phase', value: PHASE[s.phase] },
        ...(current ? [{ label: 'rule', value: `if ${show(current)} then class 1` }] : []),
        ...(s.phase === 'grow'
          ? [
              { label: 'growing set (class 1 : class 0)', value: `${s.grow.p} : ${s.grow.n}` },
              { label: 'pruning set (class 1 : class 0)', value: `${s.prune.p} : ${s.prune.n}` },
            ]
          : []),
        ...(s.phase === 'prune'
          ? [
              {
                label: 'pruning value of the rule and each shorter prefix',
                value: s.candidates
                  .map(
                    (c, k) =>
                      `${k === s.kept ? '▸ ' : ''}${c.conditions.length} cond: ${Number.isFinite(c.value) ? formatNumber(c.value) : 'covers none'}`,
                  )
                  .join('; '),
              },
            ]
          : []),
        ...(s.phase === 'accept' || s.phase === 'reject'
          ? [
              {
                label: 'description length, smallest so far',
                value: `${formatNumber(s.dl)}, ${formatNumber(s.minDl)} bits${s.reason ? ` (${s.reason})` : ''}`,
              },
            ]
          : []),
        ...(s.phase === 'optimise'
          ? [
              {
                label: 'DL with original, replacement, revision',
                value: `${formatNumber(s.dls.original)}, ${formatNumber(s.dls.replacement)}, ${formatNumber(s.dls.revision)} → ${s.chosen}`,
              },
            ]
          : []),
        { label: 'rules now', value: ruleSet.length },
        { label: 'test accuracy of the final rules', value: formatNumber(testAccuracy) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart className="min-w-0" aspect={1.45} build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={0.97} narrowAspect={1.4} narrowBelow={200} build={buildDl} />
      </div>
    </FigureFrame>
  )
}
