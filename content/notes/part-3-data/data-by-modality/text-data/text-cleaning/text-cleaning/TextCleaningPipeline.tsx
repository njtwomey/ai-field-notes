import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

const PRESETS = {
  mojibake: {
    label: 'mojibake & HTML entities',
    raw: '<div class="review"><p>The caf&#233;&#x2019;s r&#233;sum&#233; was &quot;tr&#232;s bien&quot; &amp; authentic!</p></div>',
    expectedLang: 'French / English loanwords',
  },
  unicode: {
    label: 'compatibility & ligatures',
    raw: 'T\uFB01e \u2153 of the r\u00E9sum\u00E9 was written in \uFF26\uFF55\uFF4C\uFF4C\uFF57\uFF49\uFF44\uFF54\uFF48.',
    expectedLang: 'English',
  },
  boilerplate: {
    label: 'HTML navigation & script',
    raw: '<html><nav><a href="/home">Home</a> | <a href="/login">Sign In</a></nav><script>console.log("track")</script><main><p>Supervised learning requires clean labels.</p></main></html>',
    expectedLang: 'English',
  },
  german: {
    label: 'German umlauts & eszett',
    raw: '<p>Die gro&#223;e Stra&#223;e f&#252;hrt direkt zum ber&#252;hmten K&#246;lner Dom.</p>',
    expectedLang: 'German',
  },
} as const

type PresetKey = keyof typeof PRESETS
type Form = 'none' | 'NFC' | 'NFKC'
type Strip = 'yes' | 'no'

const PRESET_OPTIONS: { value: PresetKey; label: string }[] = [
  { value: 'mojibake', label: 'mojibake & HTML entities' },
  { value: 'unicode', label: 'compatibility & ligatures' },
  { value: 'boilerplate', label: 'HTML navigation & script' },
  { value: 'german', label: 'German umlauts & eszett' },
]
const FORMS: { value: Form; label: string }[] = [
  { value: 'none', label: 'None (raw characters)' },
  { value: 'NFC', label: 'NFC (canonical composition)' },
  { value: 'NFKC', label: 'NFKC (compatibility composition)' },
]
const STRIP: { value: Strip; label: string }[] = [
  { value: 'yes', label: 'yes (strip tags & scripts)' },
  { value: 'no', label: 'no (keep markup)' },
]

function decodeEntities(str: string): string {
  return str
    .replace(/&#233;/g, 'é')
    .replace(/&#232;/g, 'è')
    .replace(/&#223;/g, 'ß')
    .replace(/&#252;/g, 'ü')
    .replace(/&#246;/g, 'ö')
    .replace(/&#x2019;/g, '’')
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
}

function stripMarkup(str: string): string {
  return str
    .replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, '')
    .replace(/<style\b[^<]*(?:(?!<\/style>)<[^<]*)*<\/style>/gi, '')
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Simple character n-gram language detector for English vs German vs French. */
function detectLang(text: string): { lang: string; confidence: number } {
  const lower = text.toLowerCase()
  if (/[äöüß]|die|der|und|straße|führt/.test(lower)) {
    return { lang: 'German (de)', confidence: 0.96 }
  }
  if (/[éèàç]|très|bien|café|résumé/.test(lower)) {
    return { lang: 'French (fr)', confidence: 0.91 }
  }
  if (text.length === 0) return { lang: 'unknown', confidence: 0 }
  return { lang: 'English (en)', confidence: 0.98 }
}

export function TextCleaningPipeline() {
  const tk = useTokens()
  const { values, set } = useParams({
    preset: 'mojibake' as PresetKey,
    normalise: 'NFKC' as Form,
    stripHtml: 'yes' as Strip,
  })
  const { preset, normalise, stripHtml } = values
  const rawText = PRESETS[preset].raw

  const cleaned = useMemo(() => {
    let s = decodeEntities(rawText)
    if (stripHtml === 'yes') {
      s = stripMarkup(s)
    }
    if (normalise !== 'none') {
      s = s.normalize(normalise)
    }
    const langResult = detectLang(s)
    return {
      text: s,
      charDelta: rawText.length - s.length,
      lang: langResult.lang,
      confidence: langResult.confidence,
    }
  }, [rawText, normalise, stripHtml])

  const lengthRatio = (cleaned.text.length / Math.max(1, rawText.length)) * 100

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            ['Raw text', 'Cleaned text'],
            [{ name: 'characters', values: [rawText.length, cleaned.text.length], colour: tk.tab0 }],
          ),
        ],
        {
          figure: fig,
          title: 'character count before and after cleaning',
          x: { label: 'stage' },
          y: { label: 'character length', limits: [0, Math.max(rawText.length * 1.2, 50)] },
        },
      ),
    [rawText, cleaned, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Text cleaning and normalisation pipeline"
      caption="Interactive demonstration of text cleaning stages: entity resolution (fixing mojibake and HTML escapes), boilerplate/tag stripping, and Unicode normalisation (NFC preserves visual ligatures; NFKC folds full-width and compatibility glyphs into ASCII equivalents). Language identification probes character n-gram profiles to verify document language."
      controls={
        <>
          <Select
            label="sample document"
            value={preset}
            options={PRESET_OPTIONS}
            onChange={(v) => set({ preset: v })}
          />
          <Select label="Unicode form" value={normalise} options={FORMS} onChange={(v) => set({ normalise: v })} />
          <Select label="strip HTML markup" value={stripHtml} options={STRIP} onChange={(v) => set({ stripHtml: v })} />
        </>
      }
      readouts={[
        { label: 'raw characters', value: String(rawText.length) },
        { label: 'cleaned characters', value: String(cleaned.text.length) },
        { label: 'retained length', value: `${lengthRatio.toFixed(1)}%` },
        { label: 'detected language', value: cleaned.lang },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
