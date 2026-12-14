import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Choice } from 'omai-render/react'
import { GROUPS, type StyleGroup, styleLatent, synthesise } from '../_shared/style-toy'

const COPIED: { value: StyleGroup; label: string }[] = [
  { value: 'coarse', label: 'coarse' },
  { value: 'middle', label: 'middle' },
  { value: 'fine', label: 'fine' },
]
const ROWS = 2
const COLUMNS = 3

/** One closed curve as a small chart without axes. */
function Shape({ curve, colour, title }: { curve: { x: number[]; y: number[] }; colour: string; title: string }) {
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ x: curve.x, y: curve.y, colour, width: 1.5 }])], {
        figure: fig,
        title,
        aspect: 'equal',
        x: { limits: [-1.6, 1.6], show: false, splitLine: false },
        y: { limits: [-1.6, 1.6], show: false, splitLine: false },
        tooltip: false,
      }),
    [curve, colour, title],
  )
  return <ResponsiveChart className="min-w-0" square build={build} />
}

/** Style mixing on a toy style-based generator: rows take most styles from source A, columns supply one group from B. */
export function StyleMixing() {
  const t = useTokens()
  const { values, set } = useParams({
    copied: 'coarse' as StyleGroup,
    psi: 1,
    noise: true as boolean,
    seedA: 1,
    seedB: 11,
  })
  const shapes = useMemo(() => {
    const a = Array.from({ length: ROWS }, (_, i) => styleLatent(values.seedA + i, values.psi))
    const b = Array.from({ length: COLUMNS }, (_, j) => styleLatent(values.seedB + j, values.psi))
    const noise = (n: number) => (values.noise ? n : null)
    const pure = (w: number[], n: number) => synthesise({ coarse: w, middle: w, fine: w }, noise(n))
    const mixed = (wa: number[], wb: number[], n: number) => {
      const ws = Object.fromEntries(GROUPS.map((g) => [g, g === values.copied ? wb : wa])) as Record<
        StyleGroup,
        number[]
      >
      return synthesise(ws, noise(n))
    }
    return {
      sourcesB: b.map((w, j) => pure(w, 100 + j)),
      rows: a.map((wa, i) => ({ source: pure(wa, i), mixes: b.map((wb) => mixed(wa, wb, i)) })),
    }
  }, [values])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Style mixing on a toy style-based generator"
      controls={
        <>
          <Choice
            label="styles copied from B"
            value={values.copied}
            options={COPIED}
            onChange={(v) => set({ copied: v })}
            width="auto"
          />
          <NumberField
            label="truncation $\psi$"
            value={values.psi}
            onChange={(v) => set({ psi: v })}
            min={0}
            max={1.5}
            step={0.05}
            ladder={[0.5, 0.7, 1]}
          />
          <Toggle label="noise inputs" value={values.noise} onChange={(v) => set({ noise: v })} />
          <NumberField
            label="first seed of A"
            value={values.seedA}
            onChange={(v) => set({ seedA: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <NumberField
            label="first seed of B"
            value={values.seedB}
            onChange={(v) => set({ seedB: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      caption="An untrained toy with StyleGAN's wiring. A mapping network sends 4-D noise $z$ to $w$; three affine maps turn $w$ into the styles of three layer groups, which draw a closed curve: the coarse group sets its overall shape (harmonics 1 and 2), the middle group its lobes (3 to 5) and the fine group a ripple (11 to 17). Each mixed shape (ink) takes all styles from its row's source A (blue, left column) except the chosen group, which comes from its column's source B (orange, top row). Copying coarse styles from B gives B's outline with A's ripple; copying fine styles changes only the ripple. Noise inputs perturb the fine ripple alone. Truncation $\psi < 1$ pulls every $w$ towards the mean, so all shapes become more alike."
    >
      <div className="grid grid-cols-4 gap-2">
        <div className="flex items-center justify-center text-sm text-muted-foreground">A ↓ · B →</div>
        {shapes.sourcesB.map((c, j) => (
          <Shape key={`b${j}`} curve={c} colour={t.tab1} title={`source B${j + 1}`} />
        ))}
        {shapes.rows.flatMap((row, i) => [
          <Shape key={`a${i}`} curve={row.source} colour={t.tab0} title={`source A${i + 1}`} />,
          ...row.mixes.map((c, j) => (
            <Shape key={`m${i}-${j}`} curve={c} colour={t.fg} title={`A${i + 1} + B${j + 1}`} />
          )),
        ])}
      </div>
    </FigureFrame>
  )
}
