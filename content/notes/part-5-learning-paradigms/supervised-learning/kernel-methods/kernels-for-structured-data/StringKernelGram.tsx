import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { FAMILY, STRINGS, type StringKernelName, stringStudy } from '../_shared/structuredKernels'

const N = STRINGS.length
/** Cells at or above this value are dark enough on the sequential ramp to need white text. */
const DARK_FROM = 0.6
const KERNEL_OPTIONS: { value: StringKernelName; label: string }[] = [
  { value: 'spectrum', label: 'k-spectrum' },
  { value: 'subsequence', label: 'gap-weighted subsequence' },
]
// Row 0 of a heatmap is drawn at the bottom, so the strings run top to bottom as row N − 1 … 0.
const label = (v: number) => (Number.isInteger(v) && v >= 1 && v <= N ? (STRINGS[v - 1] ?? '') : '')
const labelFlipped = (v: number) => (Number.isInteger(v) && v >= 1 && v <= N ? (STRINGS[N - v] ?? '') : '')

/** The normalised Gram matrix of a string kernel on eight short strings, and a kernel ridge classifier on it. */
export function StringKernelGram() {
  const { values, set } = useParams({
    kernel: 'subsequence' as StringKernelName,
    length: 2,
    decay: 0.5,
    ridge: 0.1,
  })
  const r = useMemo(
    () => stringStudy({ kernel: values.kernel, length: values.length, decay: values.decay, ridge: values.ridge }),
    [values.kernel, values.length, values.decay, values.ridge],
  )
  const flipped = useMemo(() => [...r.K].reverse(), [r.K])
  // Printed values: dark text on the light end of the ramp, white text on the dark end.
  const cells = useMemo(() => {
    const all = flipped.flatMap((row, i) => row.map((v, j) => ({ x: j + 1, y: i + 1, v })))
    const labelSet = (dark: boolean, colour: string) => {
      const chosen = all.filter((c) => c.v >= DARK_FROM === dark)
      return {
        x: chosen.map((c) => c.x),
        y: chosen.map((c) => c.y),
        labels: chosen.map((c) => c.v.toFixed(2)),
        labelPosition: 'inside' as const,
        labelColour: colour,
        labelSize: 10,
        symbol: 'none',
      }
    }
    return [labelSet(false, '#1f2937'), labelSet(true, '#ffffff')].filter((p) => p.x.length > 0)
  }, [flipped])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(flipped, {
            x: [1, N],
            y: [1, N],
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'k(s, t)',
            cellText: (v, row, col) => `k(${STRINGS[N - 1 - row]}, ${STRINGS[col]}) = ${formatNumber(v)}`,
          }),
          points(cells),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { limits: [0.5, N + 0.5], ticks: { interval: 1, rotate: 45 }, format: label, splitLine: false },
          y: { limits: [0.5, N + 0.5], ticks: { interval: 1 }, format: labelFlipped, splitLine: false },
        },
      ),
    [flipped, cells],
  )

  const looText = r.loo.map((v, i) => `${STRINGS[i]} ${v >= 0 ? '+' : ''}${v.toFixed(2)}`).join(', ')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A string kernel's Gram matrix"
      caption={`Normalised kernel values $k(s, t) / \\sqrt{k(s, s)\\, k(t, t)}$ between eight strings: four variants of GATTACA (family $+1$) and four GC-rich strings (family $-1$). The $k$-spectrum kernel counts shared substrings of length $k$. The gap-weighted subsequence kernel counts shared subsequences of length $n$, each weighted by $\\lambda$ raised to the total span it covers in both strings, so $\\lambda$ near 0 keeps only contiguous matches and $\\lambda = 1$ counts every subsequence equally. A kernel ridge classifier on this matrix alone, with no feature vectors, predicts each string's family with that string left out (exact leave-one-out from one inverse). With the 2-spectrum kernel CCGGCCG and CCGCCGG score 1: both contain CC and CG twice and GG and GC once, so the kernel cannot tell them apart.`}
      controls={
        <>
          <Choice label="kernel" value={values.kernel} options={KERNEL_OPTIONS} onChange={(v) => set({ kernel: v })} />
          <NumberField
            label={values.kernel === 'spectrum' ? 'substring length k' : 'subsequence length n'}
            value={values.length}
            onChange={(v) => set({ length: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <NumberField
            label="gap decay λ"
            value={values.decay}
            onChange={(v) => set({ decay: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="classifier ridge"
            value={values.ridge}
            onChange={(v) => set({ ridge: v })}
            min={0.001}
            max={10}
            log
            ladder={[0.01, 0.1, 1]}
          />
        </>
      }
      readouts={[
        { label: 'mean similarity within families', value: formatNumber(r.within) },
        { label: 'mean similarity between families', value: formatNumber(r.between) },
        { label: 'leave-one-out accuracy', value: `${r.correct} / ${FAMILY.length}` },
        { label: 'leave-one-out predictions', value: looText },
      ]}
    >
      <ResponsiveChart square build={build} />
    </FigureFrame>
  )
}
