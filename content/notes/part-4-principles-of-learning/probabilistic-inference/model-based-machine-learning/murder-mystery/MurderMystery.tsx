import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { factor, link, variable } from '@/components/diagram/components'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

type Weapon = 'unknown' | 'revolver' | 'dagger'
type Hair = 'unknown' | 'found' | 'absent'

/** The book's conditional probability tables: P(evidence | murderer), for Grey and for Auburn. */
const P_REVOLVER = { grey: 0.9, auburn: 0.2 }
const P_HAIR = { grey: 0.5, auburn: 0.05 }

const weaponLik = (w: Weapon, who: 'grey' | 'auburn') =>
  w === 'unknown' ? 1 : w === 'revolver' ? P_REVOLVER[who] : 1 - P_REVOLVER[who]
const hairLik = (h: Hair, who: 'grey' | 'auburn') =>
  h === 'unknown' ? 1 : h === 'found' ? P_HAIR[who] : 1 - P_HAIR[who]

/** Posterior P(Grey) from the prior and the incoming factor messages. */
function posterior(prior: number, messages: [number, number][]) {
  const g = messages.reduce((p, m) => p * m[0], prior)
  const a = messages.reduce((p, m) => p * m[1], 1 - prior)
  return g / (g + a)
}

const STEPS = [0, 1, 2]

const WEAPONS: { value: Weapon; label: string }[] = [
  { value: 'unknown', label: 'not yet' },
  { value: 'revolver', label: 'revolver' },
  { value: 'dagger', label: 'dagger' },
]
const HAIRS: { value: Hair; label: string }[] = [
  { value: 'unknown', label: 'not checked' },
  { value: 'found', label: 'found' },
  { value: 'absent', label: 'not found' },
]

/** Toggle the evidence and watch the belief about the murderer change, one factor message at a time. */
export function MurderMystery() {
  const t = useTokens()
  const { values, set } = useParams({ prior: 0.3, weapon: 'revolver' as Weapon, hair: 'found' as Hair })

  const steps = useMemo(() => {
    const wMsg: [number, number] = [weaponLik(values.weapon, 'grey'), weaponLik(values.weapon, 'auburn')]
    const hMsg: [number, number] = [hairLik(values.hair, 'grey'), hairLik(values.hair, 'auburn')]
    return [posterior(values.prior, []), posterior(values.prior, [wMsg]), posterior(values.prior, [wMsg, hMsg])]
  }, [values.prior, values.weapon, values.hair])
  const final = steps[2]
  const weaponSeen = values.weapon !== 'unknown'
  const hairSeen = values.hair !== 'unknown'
  const spec = useMemo((): DiagramSpec => graph(final, weaponSeen, hairSeen), [final, weaponSeen, hairSeen])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$P(\\text{Grey})$', x: STEPS, y: steps, colour: t.tab0, width: 2 }]),
          points([{ name: 'after each clue', x: STEPS, y: steps, colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          x: {
            label: 'clues included (0 = prior, 1 = weapon, 2 = weapon and hair)',
            limits: [0, 2],
            ticks: { interval: 1 },
          },
          y: { label: 'P(Grey is the murderer)', limits: [0, 1] },
        },
      ),
    [steps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Updating the belief about the murderer"
      caption="Choose the evidence. The murderer node is shaded by the posterior probability that Grey did it, and observed clues are filled. The chart follows $P(\text{Grey})$ (blue, ink diamonds at each step) from the prior, through the weapon factor's message, to the hair factor's message. The probabilities of each clue under each suspect are those of Model-Based Machine Learning, chapter 1."
      controls={
        <>
          <NumberField
            label="prior $P(\text{Grey})$"
            value={values.prior}
            onChange={(v) => set({ prior: v })}
            min={0.05}
            max={0.95}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <Choice label="weapon found" value={values.weapon} options={WEAPONS} onChange={(v) => set({ weapon: v })} />
          <Choice
            label="grey hair at the scene"
            value={values.hair}
            options={HAIRS}
            onChange={(v) => set({ hair: v })}
          />
        </>
      }
      readouts={[
        { label: 'prior', value: formatNumber(steps[0]) },
        { label: 'after weapon', value: formatNumber(steps[1]) },
        { label: 'after hair', value: formatNumber(steps[2]) },
        { label: 'P(Auburn)', value: formatNumber(1 - final) },
      ]}
    >
      <div className="grid grid-cols-1 items-center gap-4 md:grid-cols-2">
        <Diagram
          spec={spec}
          ariaLabel="Factor graph: a prior factor on the murderer, and two factors linking the murderer to the weapon and to the hair"
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 260} narrowAspect={350 / 260} build={build} />
      </div>
    </FigureFrame>
  )
}

function graph(pGrey: number, weaponSeen: boolean, hairSeen: boolean): DiagramSpec {
  return {
    unit: 44,
    nodes: [
      factor('prior', 2, 0, '$\\pr(m)$', 'n'),
      variable('m', 2, 1.4, '$m$', { shade: pGrey }),
      factor('fw', 0.8, 2.8, '$\\pr(w \\mid m)$', 'w'),
      factor('fh', 3.2, 2.8, '$\\pr(h \\mid m)$', 'e'),
      variable('w', 0.8, 4.2, '$w$', { filled: weaponSeen }),
      variable('h', 3.2, 4.2, '$h$', { filled: hairSeen }),
    ],
    edges: [
      link('prior', 'm', false),
      link('m', 'fw', false),
      link('m', 'fh', false),
      link('fw', 'w', false),
      link('fh', 'h', false),
    ],
  }
}
