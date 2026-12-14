import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { BINARY_LINKS, matchedLinks, type BinaryLink } from '../_shared/binomial'

type View = 'probability' | 'tail'

const ETA = Array.from({ length: 241 }, (_, i) => -6 + (12 * i) / 240)
const FLOOR = -8
const LABEL: Record<BinaryLink, string> = {
  logit: 'logistic (logit)',
  probit: 'normal (probit)',
  cloglog: 'Gumbel (complementary log-log)',
}

/** The logit, probit and complementary log-log inverse links matched at the median, in probability or tail view. */
export function MatchedLinks() {
  const t = useTokens()
  const { values, set } = useParams({ view: 'probability' as View, eta: 2.5 })
  const { view, eta } = values
  const curves = useMemo(() => matchedLinks(ETA), [])
  const here = useMemo(() => matchedLinks([eta]), [eta])

  const build = useCallback(
    (fig: Figure) => {
      const colour: Record<BinaryLink, string> = { logit: t.tab0, probit: t.tab1, cloglog: t.tab2 }
      const y = (link: BinaryLink) =>
        view === 'probability'
          ? curves[link].p
          : curves[link].tail.map((v) => {
              const l = Math.log10(v)
              return l < FLOOR ? Number.NaN : l
            })
      return cartesian(
        [
          lines(
            BINARY_LINKS.map((link) => ({
              name: LABEL[link],
              x: ETA,
              y: y(link),
              colour: colour[link],
              width: 2.5,
            })),
          ),
        ],
        {
          figure: fig,
          x: {
            label:
              '$\\eta$ (matched so that every curve has $p = \\frac{1}{2}$ and slope $\\frac{1}{4}$ at $\\eta = 0$)',
            limits: [-6, 6],
          },
          y:
            view === 'probability'
              ? { label: '$p = F(\\eta)$', limits: [0, 1] }
              : { label: '$\\log_{10}$ of the nearer tail, $\\min(p, 1 - p)$', limits: [FLOOR, 0] },
        },
      )
    },
    [curves, view, t],
  )

  const fmt = (v: number) => (v < 1e-3 ? v.toExponential(2) : formatNumber(v, { digits: 3 }))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three links for a probability"
      caption="The inverse links of the logit, probit and complementary log-log models, each shifted and scaled so that it crosses $\frac{1}{2}$ at $\eta = 0$ with the logistic slope $\frac{1}{4}$. Between $p = 0.2$ and $p = 0.8$ the three curves are close. In the tail view, the logistic tail falls by a constant factor per unit of $\eta$ on both sides, the normal tail falls faster and faster, and the complementary log-log is asymmetric: its lower tail is exponential like the logistic, its upper tail collapses as $\exp(-e^{\eta})$. Drag the vertical line to read the three probabilities at one $\eta$."
      controls={
        <Select
          label="vertical axis"
          value={view}
          options={[
            { value: 'probability', label: 'probability' },
            { value: 'tail', label: 'tail probability (log scale)' },
          ]}
          onChange={(v) => set({ view: v as View })}
        />
      }
      readouts={BINARY_LINKS.map((link) => ({
        label: `${link}: $p, 1 - p$`,
        value: `${fmt(here[link].p[0] ?? 0)}, ${fmt(eta <= 0 ? 1 - (here[link].p[0] ?? 0) : (here[link].tail[0] ?? 0))}`,
      }))}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={eta}
            onChange={(v) => set({ eta: Math.min(6, Math.max(-6, v)) })}
            min={-6}
            max={6}
            step={0.05}
            label="$\eta$"
          />
        }
      />
    </FigureFrame>
  )
}
