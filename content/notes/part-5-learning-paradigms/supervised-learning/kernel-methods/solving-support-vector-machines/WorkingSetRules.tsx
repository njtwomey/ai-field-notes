import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { type Rule, RULE_LABELS, RULES, TOL, workingSetRace } from '../_shared/workingSet'

/** Log axes cannot show zero: a suboptimality below this is drawn at it. */
const FLOOR = 1e-7
const colourOf = (t: Tokens, r: Rule) => (r === 'first-order' ? t.tab0 : t.tab1)

/**
 * SMO on the same kernel SVM dual with two working-set rules: the KKT violation that stops the solver, and the
 * distance of the dual objective from its optimum, after each pair update.
 */
export function WorkingSetRules() {
  const t = useTokens()
  const { values, set } = useParams({ C: 10, lengthScale: 0.5, n: 200, noise: 0.2, seed: 1 })
  const race = useMemo(() => workingSetRace(values), [values])
  const longest = Math.max(...RULES.map((r) => race.traces[r].steps), 1)

  const buildViolation = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...RULES.map((r) => ({
              name: RULE_LABELS[r],
              x: race.traces[r].violation.map((_, i) => i + 1),
              y: race.traces[r].violation,
              colour: colourOf(t, r),
              width: 1.5,
            })),
            { name: 'tolerance 10⁻³', x: [1, longest], y: [TOL, TOL], colour: t.muted, dash: 'dashed' as const },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'pair updates', limits: [1, longest] },
          y: { label: 'KKT violation max E(low) − min E(up)', scale: 'log', limits: [1e-4, 100] },
        },
      ),
    [race, longest, t],
  )

  const buildDual = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            RULES.map((r) => ({
              name: RULE_LABELS[r],
              x: race.traces[r].dual.map((_, i) => i + 1),
              y: race.traces[r].dual.map((d) => Math.max(race.optimum - d, FLOOR)),
              colour: colourOf(t, r),
              width: 1.5,
            })),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'pair updates', limits: [1, longest] },
          y: { label: 'dual suboptimality D* − D(α)', scale: 'log', limits: [FLOOR, 1e3] },
        },
      ),
    [race, longest, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Working-set selection: first order against second order"
      caption="SMO on the dual of a Gaussian-kernel SVM for 200 points of two noisy moons, from $\alphavec = 0$, with two rules for choosing the pair. Top: the KKT violation, the gap between the largest error over the low set and the smallest over the up set; the solver stops when it falls below $10^{-3}$. Bottom: how far the dual objective is from its optimum. The violation jumps up and down while the dual objective rises at every step. At the defaults the maximal violating pair needs about 400 updates and the second-order rule about 150, for the same 33 support vectors."
      controls={
        <>
          <NumberField
            label="C"
            value={values.C}
            onChange={(v) => set({ C: v })}
            min={0.1}
            max={1000}
            log
            ladder={[0.1, 1, 10, 100, 1000]}
          />
          <NumberField
            label="RBF length-scale ℓ"
            value={values.lengthScale}
            onChange={(v) => set({ lengthScale: v })}
            min={0.1}
            max={3}
            log
            ladder={[0.2, 0.5, 1, 2]}
          />
          <NumberField
            label="points n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={400}
            step={20}
            integer
            ladder={[50, 100, 200, 400]}
          />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...RULES.map((r) => ({ label: `updates, ${RULE_LABELS[r]}`, value: String(race.traces[r].steps) })),
        { label: 'support vectors', value: String(race.traces['second-order'].support) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={buildViolation} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildDual} />
      </div>
    </FigureFrame>
  )
}
