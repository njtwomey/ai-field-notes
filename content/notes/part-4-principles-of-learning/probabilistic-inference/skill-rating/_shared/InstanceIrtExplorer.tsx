import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useOverlay,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNearest } from 'omai-engine/numerics/spatial'
import { iccBetaThree, iccTwoPL, runExperiment } from './instanceIrt'
import { linspace, toFlat } from 'omai-engine/tensor'

type Model = '2PL' | 'beta3'
type Colour = 'difficulty' | 'discrimination' | 'label'

const FEATURE_X: [number, number] = [-4.5, 4.5]
const FEATURE_Y: [number, number] = [-2.5, 2.5]
const THETA_2PL = toFlat(linspace(-3.5, 3.5, 141))
const THETA_B3 = toFlat(linspace(0.005, 0.995, 199))

/** Tertile bands of a list of values: 0 = lowest third, 1 = middle, 2 = highest. */
function tertiles(v: number[]): number[] {
  const s = [...v].sort((a, b) => a - b)
  const lo = s[Math.floor(s.length / 3)]
  const hi = s[Math.floor((2 * s.length) / 3)]
  return v.map((x) => (x < lo ? 0 : x < hi ? 1 : 2))
}

const BAND_NAMES: Record<Colour, string[]> = {
  difficulty: ['easiest third', 'middle third', 'hardest third'],
  discrimination: ['negative ($a < 0$)', 'low ($0 \\le a < 1$)', 'high ($a \\ge 1$)'],
  label: ['given class 0', 'given class 1', 'flipped label'],
}

const MODELS: { value: Model; label: string }[] = [
  { value: '2PL', label: '2PL' },
  { value: 'beta3', label: '$\\beta^3$' },
]

const COLOURS: { value: Colour; label: string }[] = [
  { value: 'discrimination', label: 'discrimination' },
  { value: 'difficulty', label: 'difficulty' },
  { value: 'label', label: 'given label' },
]

/** A click on the chart, in data coordinates: picks the nearest point. */
function ClickPicker({ onPick }: { onPick: (p: [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        onPick([x, y])
      }}
    />
  )
}

export function InstanceIrtExplorer({ initialModel = '2PL' }: { initialModel?: Model }) {
  const tk = useTokens()
  const { values: state, set } = useParams({
    model: initialModel as Model,
    colour: 'discrimination' as Colour,
    noise: 0.15,
    seed: 1,
  })
  const [picked, setPicked] = useState<number | null>(null)

  const run = useMemo(() => runExperiment(state.seed, state.noise), [state.seed, state.noise])
  const { data, resp, hardness, twoPL, betaThree } = run
  const n = data.test.x.length

  const a = state.model === '2PL' ? twoPL.a : betaThree.a
  const difficulty = state.model === '2PL' ? twoPL.b : betaThree.delta
  const ability = state.model === '2PL' ? twoPL.theta : betaThree.theta

  // Default to the first flipped instance, so the figure opens on a mislabelled point.
  const firstFlipped = data.test.flipped.indexOf(true)
  const sel = picked ?? (firstFlipped >= 0 ? firstFlipped : 0)

  const buildFeature = useCallback(
    (fig: Figure) => {
      const group =
        state.colour === 'label'
          ? data.test.y.map((y, j) => (data.test.flipped[j] ? 2 : y))
          : state.colour === 'difficulty'
            ? tertiles(difficulty)
            : a.map((v) => (v < 0 ? 0 : v < 1 ? 1 : 2))
      const slots = [tk.tab0, tk.tab1, tk.tab2]
      const sets = [0, 1, 2].flatMap((g) => {
        const js = group.flatMap((v, j) => (v === g ? [j] : []))
        return js.length
          ? [
              {
                name: BAND_NAMES[state.colour][g],
                x: js.map((j) => data.test.x[j][0]),
                y: js.map((j) => data.test.x[j][1]),
                colour: slots[g],
              },
            ]
          : []
      })
      return cartesian(
        [
          points([
            ...sets,
            {
              name: 'selected',
              x: [data.test.x[sel][0]],
              y: [data.test.x[sel][1]],
              colour: tk.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: FEATURE_X },
          y: { label: '$x_2$', limits: FEATURE_Y },
        },
      )
    },
    [data, state.colour, difficulty, a, sel, tk],
  )

  const buildIcc = useCallback(
    (fig: Figure) => {
      const grid = state.model === '2PL' ? THETA_2PL : THETA_B3
      const curve =
        state.model === '2PL'
          ? grid.map((t) => iccTwoPL(twoPL.a[sel], twoPL.c[sel], t))
          : grid.map((t) => iccBetaThree(t, betaThree.delta[sel], betaThree.a[sel]))
      const responses = state.model === '2PL' ? resp.correct.map((row) => row[sel]) : resp.probs.map((row) => row[sel])
      return cartesian(
        [
          points([{ name: 'classifiers', x: ability, y: responses, colour: tk.tab0 }]),
          lines([{ name: 'item characteristic curve', x: grid, y: curve, colour: tk.fg, width: 2 }]),
        ],
        {
          figure: fig,
          x: {
            label: state.model === '2PL' ? 'ability $\\theta$' : 'ability $\\theta \\in (0, 1)$',
            limits: state.model === '2PL' ? [-3.5, 3.5] : [0, 1],
          },
          y: { label: state.model === '2PL' ? 'correct' : 'P(given label)', limits: [0, 1] },
        },
      )
    },
    [state.model, twoPL, betaThree, resp, ability, sel, tk],
  )

  const flagged = a.map((v) => v < 0)
  const nFlagged = flagged.filter(Boolean).length
  const nFlipped = data.test.flipped.filter(Boolean).length
  const caught = flagged.filter((f, j) => f && data.test.flipped[j]).length
  const againstBayes = flagged.filter((f, j) => f && data.test.bayes[j] < 0.5).length

  const pick = (p: [number, number]) => {
    if (!p.every(Number.isFinite)) return
    setPicked(toFlat(kNearest(data.test.x, [p], 1).indices)[0])
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Instances as test items, classifiers as respondents"
      caption={
        <>
          Two Gaussian classes; a fraction of the 70 test labels is flipped. Seventeen classifiers (QDA, LDA, naive
          Bayes, nearest centroid, k-NN and stumps on training sets of different sizes, QDA through input noise, and two
          random guessers) are trained on clean data and score every test instance. The 2PL is fitted to
          correct/incorrect; β³ to each classifier&apos;s probability of the given label (clipped to [0.01, 0.99]). Top:
          the test instances, coloured blue, orange and green by the chosen grouping; the ink diamond is the selected
          instance. Click an instance to see, below, its item characteristic curve (ink) and every classifier&apos;s
          response at its fitted ability (blue). Flipped labels sit in the negative-discrimination band; so do the few
          clean instances that lie on the other class&apos;s side of the Bayes boundary, which no classifier can tell
          from a flip.
        </>
      }
      controls={
        <>
          <Choice label="IRT model" value={state.model} options={MODELS} onChange={(v) => set({ model: v })} />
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
        {
          label: `instance ${sel + 1}:`,
          value: `label ${data.test.y[sel]}${data.test.flipped[sel] ? ' (flipped)' : ''}`,
        },
        { label: 'Bayes P(given label)', value: formatNumber(data.test.bayes[sel]) },
        { label: 'instance hardness', value: formatNumber(hardness[sel]) },
        { label: 'discrimination $a$', value: formatNumber(a[sel]) },
        {
          label: state.model === '2PL' ? 'difficulty $b$' : 'difficulty $\\delta$',
          value: formatNumber(difficulty[sel]),
        },
        {
          label: '$a < 0$:',
          value: `${nFlagged} flagged, ${caught} of ${nFlipped} flips, ${againstBayes} against the Bayes rule`,
        },
      ]}
    >
      <div className="space-y-2">
        <div role="img" aria-label="Test instances in feature space, coloured by fitted IRT parameter">
          <ResponsiveChart aspect={720 / 280} build={buildFeature} overlay={<ClickPicker onPick={pick} />} />
        </div>
        <div role="img" aria-label="Item characteristic curve of the selected instance with classifier responses">
          <ResponsiveChart aspect={720 / 300} build={buildIcc} />
        </div>
      </div>
      <p className="mt-2 text-xs text-muted-foreground">
        {n} test instances, {resp.names.length} classifiers. Best accuracy on the given labels:{' '}
        {formatNumber(Math.max(...resp.accuracy))}.
      </p>
    </FigureFrame>
  )
}
