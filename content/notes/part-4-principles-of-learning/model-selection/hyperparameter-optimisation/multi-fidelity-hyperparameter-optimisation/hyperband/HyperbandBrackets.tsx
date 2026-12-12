import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { hyperbandSchedule, successiveHalvingSchedule, type SynchronousSchedule } from 'omai-engine/tune'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { useLastResult } from '../../../_shared/figureHooks'
import { learningCurves, resumedBudget, scheduleBudget, simulate, type CurveFamily } from '../_shared/learningCurves'

const CROSSINGS = [0, 0.2, 0.4, 0.6, 0.8, 1]
const SEEDS = 20

const budgetsTo = (R: number) => Array.from({ length: R }, (_, i) => i + 1)
const slotOf = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.muted
/** A bracket's s: it has s + 1 rungs. */
const sOf = (b: SynchronousSchedule['brackets'][number]) => b.rungs.length - 1
const bracketBudget = (b: SynchronousSchedule['brackets'][number]) =>
  b.rungs.reduce((a, g) => a + g.nConfigs * g.resource, 0)
const bracketResumed = (b: SynchronousSchedule['brackets'][number]) =>
  b.rungs.reduce((a, g, i) => a + g.nConfigs * (g.resource - (i > 0 ? b.rungs[i - 1].resource : 0)), 0)

/**
 * The configuration a run returns, the best loss seen at the largest budget reached (`simulateSchedule`'s incumbent):
 * its observed loss and its true final loss. `rows` picks the curves the run sees, in order.
 */
function returnedFinal(curves: CurveFamily, schedule: SynchronousSchedule, rows?: number[]) {
  const values = rows ? rows.map((i) => curves.values[i]) : curves.values
  const end = simulate({ budgets: curves.budgets, values }, schedule)
  const pick = end.incumbent
  if (pick === undefined) return { loss: Infinity, final: NaN }
  const config = rows ? rows[pick.config] : pick.config
  return { loss: pick.loss, final: curves.final[config] }
}

/**
 * Over seeds and crossings: Hyperband against each bracket repeated s_max + 1 times (about the same budget). A
 * generator, yielding the fraction done after each seed, so the page stays responsive.
 */
function* bracketStudy(maxBudget: number, eta: number, noise: number) {
  const schedule = hyperbandSchedule({ maxResource: maxBudget, reductionFactor: eta })
  const budgets = budgetsTo(maxBudget)
  const repeats = schedule.brackets.length
  const configurations = schedule.brackets.reduce((a, b) => a + b.rungs[0].nConfigs, 0)
  const need = Math.max(configurations, ...schedule.brackets.map((b) => b.rungs[0].nConfigs * repeats))
  const brackets = schedule.brackets.map((b) =>
    successiveHalvingSchedule({
      nConfigs: b.rungs[0].nConfigs,
      minResource: b.rungs[0].resource,
      maxResource: maxBudget,
      reductionFactor: eta,
    }),
  )
  const hyperband: number[] = []
  const alone: number[][] = brackets.map(() => [])
  let done = 0
  for (const kappa of CROSSINGS) {
    let hb = 0
    const sums = brackets.map(() => 0)
    for (let s = 0; s < SEEDS; s++) {
      const curves = learningCurves(keyFromPath(0, 'hyperband/study', s), { n: need, budgets, crossing: kappa, noise })
      hb += returnedFinal(curves, schedule).final
      brackets.forEach((sh, j) => {
        const n0 = sh.brackets[0].rungs[0].nConfigs
        let bestLoss = Infinity
        let bestFinal = 0
        for (let k = 0; k < repeats; k++) {
          const r = returnedFinal(
            curves,
            sh,
            Array.from({ length: n0 }, (_, i) => n0 * k + i),
          )
          if (r.loss < bestLoss) {
            bestLoss = r.loss
            bestFinal = r.final
          }
        }
        sums[j] += bestFinal
      })
      done += 1
      yield done / (CROSSINGS.length * SEEDS)
    }
    hyperband.push(hb / SEEDS)
    sums.forEach((v, j) => alone[j].push(v / SEEDS))
  }
  return { maxBudget, eta, noise, hyperband, alone }
}

type Study = { maxBudget: number; eta: number; noise: number; hyperband: number[]; alone: number[][] }

/**
 * Hyperband's brackets as a table of n_i and r_i with their budgets, one run over seeded learning curves, and the
 * final loss each bracket and Hyperband return at equal budget as the curves cross more.
 */
export function HyperbandBrackets() {
  const { values: state, set } = useParams({ maxBudget: 27, eta: 3, crossing: 0.8, noise: 0.01, seed: 1 })
  const { maxBudget, eta, crossing, noise, seed } = state

  const schedule = useMemo(() => hyperbandSchedule({ maxResource: maxBudget, reductionFactor: eta }), [maxBudget, eta])
  const sMax = schedule.brackets.length - 1
  const configurations = schedule.brackets.reduce((a, b) => a + b.rungs[0].nConfigs, 0)

  // One Hyperband run on one family of curves: what each bracket returns.
  const single = useMemo(() => {
    const curves = learningCurves(keyFromPath(0, 'hyperband', seed), {
      n: configurations,
      budgets: budgetsTo(maxBudget),
      crossing,
      noise,
    })
    const end = simulate(curves, schedule)
    const final = curves.final
    const brackets = schedule.brackets.map((b) => {
      const ev = end.evaluations.filter((e) => e.bracket === b.bracket)
      const top = Math.max(...ev.map((e) => e.rung))
      const atTop = ev.filter((e) => e.rung === top)
      const pick = atTop.reduce((a, e) => (e.loss < a.loss ? e : a), atTop[0])
      const members = ev.filter((e) => e.rung === 0).map((e) => e.config)
      const bestMember = members.reduce((a, i) => (final[i] < final[a] ? i : a), members[0])
      return { pick: final[pick.config], survived: atTop.some((e) => e.config === bestMember) }
    })
    return { brackets, hyperband: end.incumbent ? final[end.incumbent.config] : NaN, best: final[curves.best] }
  }, [schedule, configurations, maxBudget, crossing, noise, seed])

  const stages = useMemo(
    () => [{ name: 'running the brackets', run: () => bracketStudy(maxBudget, eta, noise) }],
    [maxBudget, eta, noise],
  )
  const job = useJob<Study>({ stages, inputs: [maxBudget, eta, noise] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const shown = study !== undefined && study.alone.length === schedule.brackets.length ? study : undefined
      return cartesian(
        shown === undefined
          ? []
          : [
              lines([
                ...shown.alone.map((ys, j) => ({
                  name: `bracket s = ${sOf(schedule.brackets[j])}, ×${sMax + 1}`,
                  x: CROSSINGS,
                  y: ys,
                  colour: slotOf(t, j),
                  width: 2,
                  markers: true,
                  opacity: stale ? 0.4 : 1,
                })),
                {
                  name: 'Hyperband',
                  x: CROSSINGS,
                  y: shown.hyperband,
                  colour: t.fg,
                  width: 3,
                  markers: true,
                  opacity: stale ? 0.4 : 1,
                },
              ]),
            ],
        {
          figure: fig,
          x: { label: 'crossing κ', limits: [0, 1] },
          y: { label: 'mean final loss of the returned configuration' },
        },
      )
    },
    [study, schedule, sMax, stale, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hyperband's brackets and the hedge they buy"
      caption="The table lists Hyperband's brackets for the maximum budget R and reduction factor η: bracket s starts n₀ configurations at budget R/η^s and runs successive halving, so each bracket spends about (s_max + 1)R. Its last two columns come from one run over a seeded family of learning curves at the chosen crossing κ: the final loss of the configuration each bracket returns, and whether the bracket's own best configuration reached its last rung. The chart averages over 20 seeds: each coloured line is one bracket repeated s_max + 1 times, which costs about as much as one Hyperband run; the ink line is Hyperband. The most aggressive bracket wins when early rankings hold (small κ) and collapses when curves cross; Hyperband is never the best and never far from it."
      controls={
        <>
          <NumberField
            label="maximum budget R"
            value={maxBudget}
            onChange={(v) => set({ maxBudget: v })}
            min={3}
            max={81}
            integer
            ladder={[9, 27, 81]}
            slider={false}
          />
          <NumberField
            label="reduction factor η"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={2}
            max={4}
            integer
            ladder={[2, 3, 4]}
            slider={false}
          />
          <NumberField
            label="crossing κ (this run)"
            value={crossing}
            onChange={(v) => set({ crossing: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.1}
            ladder={[0, 0.01, 0.03]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'brackets s_max + 1', value: String(sMax + 1) },
        { label: 'configurations started', value: String(configurations) },
        {
          label: 'total budget (resumed)',
          value: `${formatNumber(scheduleBudget(schedule))} (${formatNumber(resumedBudget(schedule))})`,
        },
        { label: 'this run: Hyperband returns', value: formatNumber(single.hyperband) },
        { label: 'this run: best final loss', value: formatNumber(single.best) },
      ]}
    >
      <div className="flex flex-col gap-3">
        {job.phase === 'running' && (
          <div className="text-xs text-muted-foreground">
            {job.stageName}… {Math.round(100 * job.progress)}%
          </div>
        )}
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>bracket s</TableHead>
              <TableHead>rungs n_i @ r_i</TableHead>
              <TableHead className="text-right">budget</TableHead>
              <TableHead className="text-right">resumed</TableHead>
              <TableHead className="text-right">returns (this run)</TableHead>
              <TableHead className="text-center">own best survives</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {schedule.brackets.map((b, j) => (
              <TableRow key={b.bracket}>
                <TableCell className="py-1 font-mono text-xs">{sOf(b)}</TableCell>
                <TableCell className="py-1 font-mono text-xs">
                  {b.rungs.map((g) => `${g.nConfigs}@${formatNumber(g.resource)}`).join(' → ')}
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {formatNumber(bracketBudget(b))}
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {formatNumber(bracketResumed(b))}
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {formatNumber(single.brackets[j].pick)}
                </TableCell>
                <TableCell className="py-1 text-center text-xs">{single.brackets[j].survived ? '✓' : '✗'}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </FigureFrame>
  )
}
