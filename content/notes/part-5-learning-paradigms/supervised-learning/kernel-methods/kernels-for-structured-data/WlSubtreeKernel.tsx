import { useCallback, useMemo } from 'react'
import { bars, cartesian, type Layer, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { type Molecule, pairById, PAIRS, wlStudy } from '../_shared/structuredKernels'

const PAIR_OPTIONS = PAIRS.map((p) => ({ value: p.id, label: p.label }))
const MAX_ROUNDS = 3

const slotColour = (t: Tokens, k: number) =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

/** The layers of one molecule: bonds as one broken line, atoms coloured and labelled by their WL colour. */
function moleculeLayers(m: Molecule, colours: readonly number[], t: Tokens): Layer[] {
  const ids = [...new Set(colours)].sort((a, b) => a - b)
  return [
    lines([
      {
        name: 'bonds',
        x: m.edges.flatMap(([a, b]) => [m.pos[a][0], m.pos[b][0], NaN]),
        y: m.edges.flatMap(([a, b]) => [m.pos[a][1], m.pos[b][1], NaN]),
        colour: t.muted,
        width: 2,
      },
    ]),
    points(
      ids.map((c) => {
        const atoms = m.pos.map((_, v) => v).filter((v) => colours[v] === c)
        return {
          name: `colour ${c + 1}`,
          x: atoms.map((v) => m.pos[v][0]),
          y: atoms.map((v) => m.pos[v][1]),
          labels: atoms.map((v) => `${m.atoms[v]} ${c + 1}`),
          labelOffset: [8, -10] as [number, number],
          labelColour: t.fg,
          colour: slotColour(t, c),
          size: 16,
        }
      }),
    ),
  ]
}

/** Weisfeiler-Lehman subtree features of two molecules and the kernel between them. */
export function WlSubtreeKernel() {
  const t = useTokens()
  const { values, set } = useParams({ pair: 'propanol' as string, rounds: 1 })
  const pair = pairById(values.pair)
  const r = useMemo(() => wlStudy(pair, values.rounds), [pair, values.rounds])
  const last = r.colours[r.colours.length - 1]

  const range = useMemo(() => {
    const all = [...pair.left.pos, ...pair.right.pos]
    const xs = all.map((p) => p[0])
    const ys = all.map((p) => p[1])
    const pad = 0.6
    return {
      x: [Math.min(...xs) - pad, Math.max(...xs) + pad] as [number, number],
      y: [Math.min(...ys) - pad, Math.max(...ys) + pad] as [number, number],
    }
  }, [pair])

  const panel = useCallback(
    (side: 0 | 1) => (fig: Figure) => {
      const m = side === 0 ? pair.left : pair.right
      return cartesian(moleculeLayers(m, last[side], t), {
        figure: fig,
        title: m.name,
        aspect: 'equal',
        legend: false,
        x: { show: false, splitLine: false, limits: range.x },
        y: { show: false, splitLine: false, limits: range.y },
      })
    },
    [pair, last, t, range],
  )
  const buildLeft = useMemo(() => panel(0), [panel])
  const buildRight = useMemo(() => panel(1), [panel])

  const buildFeatures = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            r.features.map((f) => `${f.round}:${f.colour + 1}`),
            [
              { name: pair.left.name, values: r.features.map((f) => f.left), colour: t.tab0 },
              { name: pair.right.name, values: r.features.map((f) => f.right), colour: t.tab1 },
            ],
          ),
        ],
        {
          figure: fig,
          x: { label: 'feature (round : colour)', ticks: { interval: 0, rotate: r.features.length > 12 ? 45 : 0 } },
          y: { label: 'count' },
        },
      ),
    [r.features, pair, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Weisfeiler-Lehman subtree features of two molecules"
      caption={`Heavy-atom graphs with the atom symbol as each node's starting label. Each round of Weisfeiler-Lehman relabelling gives an atom a new colour for each distinct pair of its old colour and the sorted list of its neighbours' old colours, numbered jointly over both molecules, so equal numbers mean equal rooted subtrees. The atoms show their colour after the last round. The bars count each colour of rounds 0 to $h$ in each molecule; the kernel is the dot product of the two count vectors, summed over the rounds. Ethanol and dimethyl ether share their round-0 counts and nothing after; the propanols share two round-1 colours; decalin and bicyclopentyl have equal counts in every round, so the kernel calls them identical.`}
      controls={
        <>
          <Select label="molecules" value={values.pair} options={PAIR_OPTIONS} onChange={(v) => set({ pair: v })} />
          <NumberField
            label="rounds h"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={0}
            max={MAX_ROUNDS}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: `k(${pair.left.name}, ${pair.right.name})`, value: formatNumber(r.K[0][1]) },
        { label: 'per round', value: r.perRound.map((v) => formatNumber(v)).join(' + ') },
        { label: `k(${pair.left.name}, itself)`, value: formatNumber(r.K[0][0]) },
        { label: `k(${pair.right.name}, itself)`, value: formatNumber(r.K[1][1]) },
        { label: 'normalised kernel', value: formatNumber(r.normalised) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <div className="grid grid-cols-2 gap-2">
          <ResponsiveChart aspect={1.3} build={buildLeft} />
          <ResponsiveChart aspect={1.3} build={buildRight} />
        </div>
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={buildFeatures} />
      </div>
    </FigureFrame>
  )
}
