import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { attributeData, attributeScores, CLASSES, generalisedAccuracy } from '../_shared/attributes'

const GAMMA_MAX = 10
const GAMMAS = Array.from({ length: 51 }, (_, i) => (GAMMA_MAX * i) / 50)
const IDX = CLASSES.map((_, c) => c)
const pct = (v: number) => `${formatNumber(100 * v)}%`

/**
 * Direct attribute prediction on a synthetic seven-class problem with two unseen classes: accuracy on seen and unseen
 * classes against the calibration γ subtracted from seen-class scores, and per-class accuracy at the chosen γ.
 */
export function AttributeTransfer() {
  const t = useTokens()
  const { values, set } = useParams({ gamma: 0, noise: 2, offset: 1.5, perClass: 40, seed: 1 })
  const { gamma, noise, offset, perClass, seed } = values

  const scored = useMemo(() => {
    const data = attributeData({ perClass, noise, offset, seed })
    return { scores: attributeScores(data), testClass: data.testClass }
  }, [perClass, noise, offset, seed])
  const sweep = useMemo(() => GAMMAS.map((g) => generalisedAccuracy(scored.scores, scored.testClass, g)), [scored])
  const now = useMemo(() => generalisedAccuracy(scored.scores, scored.testClass, gamma), [scored, gamma])
  const zsl = useMemo(() => generalisedAccuracy(scored.scores, scored.testClass, 0, 'unseen').unseen, [scored])

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'seen classes', x: GAMMAS, y: sweep.map((r) => r.seen), colour: t.tab0, width: 2 },
            { name: 'unseen classes', x: GAMMAS, y: sweep.map((r) => r.unseen), colour: t.tab1, width: 2 },
            {
              name: 'harmonic mean $H$',
              x: GAMMAS,
              y: sweep.map((r) => r.harmonic),
              colour: t.fg,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'calibration $\\gamma$ subtracted from seen-class log-scores', limits: [0, GAMMA_MAX] },
          y: { label: 'mean per-class accuracy', limits: [0, 1] },
        },
      ),
    [sweep, t],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const layer = (seen: boolean, name: string, colour: string) => {
        const cs = IDX.filter((c) => CLASSES[c]?.seen === seen)
        return histogram(cs, {
          bins: cs.flatMap((k) => [k - 0.4, k + 0.4]),
          weights: cs.map((c) => now.perClass[c] ?? 0),
          name,
          colour,
        })
      }
      return cartesian([layer(true, 'seen', t.tab0), layer(false, 'unseen', t.tab1)], {
        figure: fig,
        x: {
          label: 'class',
          limits: [-0.6, CLASSES.length - 0.4],
          format: (v) => (Number.isInteger(v) ? (CLASSES[v]?.name ?? '') : ''),
          ticks: { interval: 1, rotate: 30 },
        },
        y: { label: `accuracy at $\\gamma = ${formatNumber(gamma)}$`, limits: [0, 1.05] },
      })
    },
    [now, gamma, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recognising zebras from stripes and hooves"
      caption="Seven synthetic classes are described by three attributes (striped, hooved, aquatic); zebra and clownfish never appear in training. Each input is a mix of its class's attributes, a class-specific offset the attributes do not describe, and noise. One logistic regression per attribute is fitted on the five seen classes, and a test input goes to the class whose attribute pattern is most probable. Among all seven classes, the seen ones win too often: subtracting $\gamma$ from their log-scores trades seen (blue) for unseen (orange) accuracy; the dashed ink line is their harmonic mean $H$. The bars give each class's accuracy at the chosen $\gamma$. Drag the line to set $\gamma$."
      controls={
        <>
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.5}
            max={3}
            step={0.1}
          />
          <NumberField
            label="class-specific variation"
            value={offset}
            onChange={(v) => set({ offset: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="training rows per seen class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={5}
            max={200}
            step={5}
            integer
            ladder={[20, 40, 100]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            step={1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'zero-shot accuracy (unseen candidates only)', value: pct(zsl) },
        { label: 'seen accuracy, all candidates', value: pct(now.seen) },
        { label: 'unseen accuracy, all candidates', value: pct(now.unseen) },
        { label: 'harmonic mean H', value: pct(now.harmonic) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0}
              max={GAMMA_MAX}
              step={0.1}
              label="$\gamma$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildBars} />
      </div>
    </FigureFrame>
  )
}
