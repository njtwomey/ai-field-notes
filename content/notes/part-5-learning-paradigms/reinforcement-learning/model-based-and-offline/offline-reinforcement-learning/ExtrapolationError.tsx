import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type Choice, extrapolationStudy, GRID } from '../_shared/extrapolation'

/**
 * Extrapolation error in one state with a continuous action: a polynomial Q-function fitted to logged rewards, its
 * unconstrained maximum, a BCQ-style batch-constrained choice and a BEAR-style support-constrained choice, each with the
 * value it believes and the reward it would get.
 */
export function ExtrapolationError() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 30,
    mean: -0.2,
    sd: 0.3,
    degree: 4,
    samples: 10,
    phi: 0.05,
    epsilon: 0.3,
    seed: 3,
  })
  const { n, mean, sd, degree, samples, phi, epsilon, seed } = values
  const r = useMemo(
    () => extrapolationStudy({ n, mean, sd, degree, samples, phi, epsilon, seed }),
    [n, mean, sd, degree, samples, phi, epsilon, seed],
  )
  const methods = useMemo(
    (): { name: string; choice: Choice; colour: string }[] => [
      { name: 'unconstrained maximum', choice: r.naive, colour: t.tab3 },
      { name: 'batch-constrained (BCQ)', choice: r.bcq, colour: t.tab1 },
      { name: 'support-constrained (BEAR)', choice: r.support, colour: t.tab2 },
    ],
    [r, t],
  )
  const top = Math.max(1.5, Math.min(4, Math.max(...methods.map((m) => m.choice.believed)) + 0.3))

  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true expected reward', x: GRID, y: r.truth, colour: t.fg, dash: 'dashed', width: 1.5 },
            { name: 'fitted Q', x: GRID, y: r.q, colour: t.tab0, width: 2 },
          ]),
          points([{ name: 'logged actions and rewards', x: r.actions, y: r.rewards, colour: t.muted, size: 4 }]),
          lines(
            methods.map((m) => ({
              name: `${m.name}: believed and actual`,
              x: [m.choice.action, m.choice.action],
              y: [Math.min(top, m.choice.believed), m.choice.actual],
              colour: m.colour,
              width: 2,
            })),
          ),
          points(
            methods.map((m) => ({
              x: [m.choice.action],
              y: [Math.min(top, m.choice.believed)],
              colour: m.colour,
              symbol: 'diamond',
              size: 9,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'value of each action: fitted against true',
          x: { label: 'action $a$', limits: [-1, 1] },
          y: { label: 'reward', limits: [-1.5, top] },
        },
      ),
    [r, methods, top, t],
  )

  const peak = Math.max(...r.density)
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'behaviour model (Gaussian fitted to the logged actions)', x: GRID, y: r.density, colour: t.tab0 },
          ]),
          points([
            {
              name: 'BCQ: actions sampled from the behaviour model',
              x: r.bcq.candidates,
              y: r.bcq.candidates.map(() => 0),
              colour: t.tab1,
              size: 5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'estimated behaviour density',
          x: { label: 'action $a$', limits: [-1, 1] },
          y: { label: 'density', limits: [0, Math.max(0.5, peak * 1.15)] },
        },
      ),
    [r, peak, t],
  )

  const show = (c: Choice) =>
    `a = ${formatNumber(c.action)}: believed ${formatNumber(c.believed)}, true ${formatNumber(c.actual)}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Extrapolation error and two ways to stay near the data"
      caption="One state and a continuous action $a$ in $[-1, 1]$. The true expected reward (dashed) is $1 - 2(a - 0.4)^2$, best at $a = 0.4$. A behaviour policy logs $n$ actions from a Gaussian with the given mean and standard deviation, each with a reward that has Gaussian noise of standard deviation 0.1 (grey dots). A polynomial fitted by least squares stands in for the learned Q-function. The unconstrained maximum of the fitted Q, which is what the max in a Q-learning target computes, often lands where there are no data and the fit extrapolates upward. Each method's diamond marks the value the fitted Q believes; its vertical segment ends at the true reward. The batch-constrained choice, in the manner of BCQ, samples actions from a Gaussian fitted to the logged actions (the orange dots along the bottom of the lower panel), nudges each by at most $\Phi$ towards a higher fitted value and keeps the best. The support-constrained choice, in the manner of BEAR, maximises the fitted Q over all actions whose estimated behaviour density is at least $\varepsilon$. Drag the horizontal line in the lower panel to set $\varepsilon$."
      controls={
        <>
          <NumberField
            label="logged actions $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={500}
            step={1}
            integer
            ladder={[10, 30, 100]}
          />
          <NumberField
            label="behaviour mean"
            value={mean}
            onChange={(v) => set({ mean: v })}
            min={-0.9}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="behaviour standard deviation"
            value={sd}
            onChange={(v) => set({ sd: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={(v) => set({ degree: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="BCQ: sampled actions"
            value={samples}
            onChange={(v) => set({ samples: v })}
            min={1}
            max={100}
            step={1}
            integer
            ladder={[1, 10, 50]}
          />
          <NumberField
            label="BCQ: largest nudge $\Phi$"
            value={phi}
            onChange={(v) => set({ phi: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0, 0.05, 0.3]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        ...methods.map((m) => ({ label: m.name, value: show(m.choice) })),
        { label: 'best action', value: 'a = 0.4: true 1' },
        { label: 'support threshold $\\varepsilon$', value: formatNumber(epsilon) },
      ]}
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 300} build={buildValues} />
        <ResponsiveChart
          aspect={720 / 170}
          build={buildDensity}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="y"
              value={epsilon}
              onChange={(y) => set({ epsilon: Math.max(0, Math.min(peak, y)) })}
              min={0}
              max={Math.max(0.5, peak * 1.15)}
              step={0.01}
              label="support threshold $\varepsilon$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
