import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNearest } from 'omai-engine/numerics/spatial'
import { toArray } from 'omai-engine/tensor'
import { instanceHardness, respond, simulate, type Point } from '../_shared/instanceIrt'

type Colour = 'ih' | 'kdn' | 'label'

const COLOURS: { value: Colour; label: string }[] = [
  { value: 'ih', label: 'instance hardness' },
  { value: 'kdn', label: 'kDN' },
  { value: 'label', label: 'given label' },
]

const K = 5

/** k-disagreeing neighbours: the share of an instance's k nearest neighbours in the dataset with another label. */
function kdn(x: Point[], y: number[], k: number): number[] {
  const near = toArray(kNearest(x, undefined, k, { excludeSelf: true }).indices) as number[][]
  return near.map((row, i) => row.filter((j) => y[j] !== y[i]).length / k)
}

const NAMES: Record<Colour, string[]> = {
  ih: ['IH $< 1/3$', '$1/3 \\le$ IH $< 2/3$', 'IH $\\ge 2/3$'],
  kdn: ['kDN = 0', 'kDN = 0.2 or 0.4', 'kDN $\\ge 0.6$'],
  label: ['given class 0', 'given class 1', 'flipped label'],
}

export function HardnessMap() {
  const t = useTokens()
  const { values: state, set } = useParams({ colour: 'ih' as Colour, noise: 0.1, seed: 1 })

  const run = useMemo(() => {
    const data = simulate(state.seed, state.noise)
    const resp = respond(data, state.seed)
    return { data, ih: instanceHardness(resp.probs), kdn: kdn(data.test.x, data.test.y, K) }
  }, [state.seed, state.noise])
  const { data, ih } = run

  const build = useCallback(
    (fig: Figure) => {
      const group =
        state.colour === 'label'
          ? data.test.y.map((y, j) => (data.test.flipped[j] ? 2 : y))
          : state.colour === 'ih'
            ? ih.map((v) => (v < 1 / 3 ? 0 : v < 2 / 3 ? 1 : 2))
            : run.kdn.map((v) => (v === 0 ? 0 : v < 0.5 ? 1 : 2))
      const slots = [t.tab0, t.tab1, t.tab2]
      const sets = [0, 1, 2].flatMap((g) => {
        const js = group.flatMap((v, j) => (v === g ? [j] : []))
        return js.length
          ? [
              {
                name: NAMES[state.colour][g],
                x: js.map((j) => data.test.x[j][0]),
                y: js.map((j) => data.test.x[j][1]),
                colour: slots[g],
              },
            ]
          : []
      })
      return cartesian([points(sets)], {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x_1$', limits: [-4.5, 4.5] },
        y: { label: '$x_2$', limits: [-2.5, 2.5] },
      })
    },
    [data, ih, run.kdn, state.colour, t],
  )

  const build2 = useCallback(
    (fig: Figure) => {
      // Spread the five possible kDN values sideways so that tied points stay visible.
      const jitter = data.test.x.map((_, j) => ((j * 0.618) % 1) * 0.1 - 0.05)
      const x = run.kdn.map((v, j) => v + jitter[j])
      const pick = (flip: boolean) => data.test.flipped.flatMap((f, j) => (f === flip ? [j] : []))
      const sets = [
        { name: 'clean label', js: pick(false), colour: t.tab0 },
        { name: 'flipped label', js: pick(true), colour: t.tab2 },
      ]
        .filter((s) => s.js.length > 0)
        .map((s) => ({ name: s.name, x: s.js.map((j) => x[j]), y: s.js.map((j) => ih[j]), colour: s.colour }))
      return cartesian([points(sets)], {
        figure: fig,
        x: { label: 'kDN ($k = 5$)', limits: [-0.1, 1.1] },
        y: { label: 'instance hardness', limits: [0, 1] },
      })
    },
    [data, ih, run.kdn, t],
  )

  const flipped = data.test.flipped
  const meanOf = (v: number[], pick: (j: number) => boolean) => {
    const sel = v.filter((_, j) => pick(j))
    return sel.length ? sel.reduce((a, b) => a + b, 0) / sel.length : NaN
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Instance hardness from a population of classifiers, and one of its explanations"
      caption="Seventy test instances from two overlapping Gaussian classes, with a fraction of the labels flipped. Instance hardness (IH) is one minus the mean probability that seventeen classifiers of different skill give the instance's label. kDN is the share of its five nearest neighbours with another label; it needs no classifiers. Colour the points (blue, orange, green by band) by either, or by the label. The lower chart plots one against the other, clean labels in blue and flipped ones in green: flipped labels sit at the top right, boundary points in the middle."
      controls={
        <>
          <Select label="colour by" value={state.colour} options={COLOURS} onChange={(v) => set({ colour: v })} />
          <NumberField
            label="label noise rate"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.3}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'mean IH, clean labels', value: formatNumber(meanOf(ih, (j) => !flipped[j])) },
        { label: 'mean IH, flipped labels', value: formatNumber(meanOf(ih, (j) => flipped[j])) },
        { label: 'mean kDN, flipped labels', value: formatNumber(meanOf(run.kdn, (j) => flipped[j])) },
      ]}
    >
      <div className="space-y-2">
        <div role="img" aria-label="Test instances in feature space coloured by hardness">
          <ResponsiveChart aspect={720 / 280} build={build} />
        </div>
        <div role="img" aria-label="Instance hardness against k-disagreeing neighbours">
          <ResponsiveChart aspect={720 / 300} build={build2} />
        </div>
      </div>
    </FigureFrame>
  )
}
