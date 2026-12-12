/**
 * The weather tool of the function-calling note. A 15-token vocabulary holds the pieces of a JSON call, the automaton
 * of the tool's argument schema says which pieces may come next, and a scripted model gives next-token probabilities
 * that follow what each request asks for. The engine's `automatonConstraint` masks the tokens the schema forbids, and
 * `generate` decodes the call greedily with and without the mask. `checkArguments` then validates a finished call
 * against the schema, as the host would before running the tool.
 */
import {
  automatonConstraint,
  generate,
  type DecodeStep,
  type LanguageModel,
  type TokenAutomaton,
  type TokenBatch,
  type Tokenizer,
} from 'omai-engine/nn'
import { tensor, toArray, type Value } from 'omai-engine/tensor'

/** Token labels: token i is CALL_TOKENS[i]. `prose` stands for any token of a plain-text reply. */
export const CALL_TOKENS = [
  '{',
  '}',
  ':',
  ',',
  '"city"',
  '"unit"',
  '"date"',
  '"Cork"',
  '"Paris"',
  '"celsius"',
  '"fahrenheit"',
  '"kelvin"',
  '"tomorrow"',
  'prose',
  '⟨end⟩',
] as const

const OPEN = 0
const CLOSE = 1
const COLON = 2
const COMMA = 3
const CITY = 4
const UNIT = 5
const DATE = 6
const CORK = 7
const PARIS = 8
const CELSIUS = 9
const FAHRENHEIT = 10
const KELVIN = 11
const TOMORROW = 12
const PROSE = 13
/** The end token, which also starts each call. */
export const END = 14
const V = CALL_TOKENS.length
const KEYS = [CITY, UNIT, DATE]
const isString = (t: number) => t >= CITY && t <= TOMORROW

/** The tool declaration as the model sees it in its prompt. */
export const WEATHER_SCHEMA = `{"name": "get_weather", "description": "Current temperature in a city",
 "parameters": {"type": "object",
   "properties": {"city": {"type": "string"},
                  "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
   "required": ["city", "unit"], "additionalProperties": false}}`

/** What the automaton expects in each state. */
export const CALL_STATES = [
  'open the object: {',
  'first key: "city"',
  'colon after "city"',
  'value of city: any string',
  'comma after the city',
  'second key: "unit"',
  'colon after "unit"',
  'value of unit: "celsius" or "fahrenheit"',
  'close the object: }',
  'complete call: only ⟨end⟩',
] as const

/**
 * The automaton of the schema over token ids, with the keys in schema order as strict modes emit them: state 3 takes
 * any string token, state 7 only the two values of the enumeration, and state 9 accepts. Written by hand for this one
 * schema; it stands in for a missing engine compiler from JSON Schema to a token automaton (OMAI_ENGINE_GAPS.md,
 * language-model-agents-1), as `checkArguments` stands in for a schema validator.
 */
export const callAutomaton: TokenAutomaton<number> = {
  start: 0,
  next: (s, t) => {
    if (s === 0) return t === OPEN ? 1 : undefined
    if (s === 1) return t === CITY ? 2 : undefined
    if (s === 2 || s === 6) return t === COLON ? s + 1 : undefined
    if (s === 3) return isString(t) ? 4 : undefined
    if (s === 4) return t === COMMA ? 5 : undefined
    if (s === 5) return t === UNIT ? 6 : undefined
    if (s === 7) return t === CELSIUS || t === FAHRENHEIT ? 8 : undefined
    if (s === 8) return t === CLOSE ? 9 : undefined
    return undefined
  },
  accepting: (s) => s === 9,
}

/** The allowed-token constraint of the schema. */
export const callConstraint = automatonConstraint(callAutomaton, V, END)

/** The automaton's state after some generated tokens (undefined once a token leaves the schema). */
export function callState(generated: readonly number[]): number | undefined {
  let s: number | undefined = callAutomaton.start
  for (const t of generated) {
    if (s === undefined || t === END) break
    s = callAutomaton.next(s, t)
  }
  return s
}

/** A user request: its text, the keys the model means to write in order, and its probabilities for each value. */
export interface WeatherRequest {
  readonly id: RequestId
  readonly label: string
  readonly text: string
  readonly keys: readonly number[]
  readonly values: Readonly<Record<number, readonly (readonly [token: number, p: number])[]>>
}

export type RequestId = 'cork' | 'kelvin' | 'tomorrow'

const CITY_VALUES = [
  [CORK, 0.86],
  [PARIS, 0.06],
] as const
const UNIT_VALUES = [
  [CELSIUS, 0.8],
  [FAHRENHEIT, 0.15],
  [KELVIN, 0.03],
] as const

/** The three requests of the figure. */
export const REQUESTS: readonly WeatherRequest[] = [
  {
    id: 'cork',
    label: 'weather in Cork',
    text: 'What is the temperature in Cork right now?',
    keys: [CITY, UNIT],
    values: { [CITY]: CITY_VALUES, [UNIT]: UNIT_VALUES },
  },
  {
    id: 'kelvin',
    label: 'in kelvin',
    text: 'What is the temperature in Cork, in kelvin?',
    keys: [CITY, UNIT],
    values: {
      [CITY]: CITY_VALUES,
      [UNIT]: [
        [KELVIN, 0.7],
        [CELSIUS, 0.2],
        [FAHRENHEIT, 0.08],
      ],
    },
  },
  {
    id: 'tomorrow',
    label: 'tomorrow',
    text: 'Will it be warm in Cork tomorrow?',
    keys: [CITY, DATE, UNIT],
    values: { [CITY]: CITY_VALUES, [UNIT]: UNIT_VALUES, [DATE]: [[TOMORROW, 0.9]] },
  },
]

/** The request with the given id. */
export function requestOf(id: RequestId): WeatherRequest {
  const found = REQUESTS.find((r) => r.id === id)
  if (!found) throw new Error(`unknown request ${id}`)
  return found
}

/** Probabilities for the listed tokens, the rest of the mass spread evenly over the other tokens. */
function spread(listed: readonly (readonly [number, number])[]): number[] {
  const p = new Array<number>(V).fill(0)
  let used = 0
  for (const [t, q] of listed) {
    p[t] = (p[t] ?? 0) + q
    used += q
  }
  const others = V - new Set(listed.map(([t]) => t)).size
  for (let t = 0; t < V; t++) if (!listed.some(([u]) => u === t)) p[t] = Math.max(0, 1 - used) / others
  return p
}

/**
 * The scripted model's next-token probabilities after a prefix of a call. The model reads the prefix as JSON: after
 * `{` or `,` it writes the next key it means to write, after a key a colon, after a colon a value for that key, after
 * a value a comma while it has keys left and otherwise `}`, and after `}` the end token.
 *
 * @param request - The request the model is answering.
 * @param prefix - The call so far (without the start token).
 * @returns Probabilities over the 15 tokens.
 */
export function nextProbabilities(request: WeatherRequest, prefix: readonly number[]): number[] {
  const last = prefix[prefix.length - 1]
  if (last === undefined)
    return spread([
      [OPEN, 0.92],
      [PROSE, 0.06],
    ])
  const written = prefix.filter((t, i) => KEYS.includes(t) && (prefix[i - 1] === OPEN || prefix[i - 1] === COMMA))
  const left = request.keys.filter((k) => !written.includes(k))
  const before = prefix[prefix.length - 2]
  if (last === OPEN || last === COMMA) {
    const [want] = left
    const rest = KEYS.filter((k) => k !== want && !written.includes(k))
    return spread([
      ...(want === undefined ? [] : [[want, 0.86] as const]),
      ...rest.map((k) => [k, 0.1 / rest.length] as const),
    ])
  }
  if (KEYS.includes(last) && (before === OPEN || before === COMMA)) return spread([[COLON, 0.95]])
  if (last === COLON && before !== undefined) {
    const values = request.values[before]
    return spread(values ?? [[CORK, 0.9]])
  }
  if (isString(last) && before === COLON)
    return spread(
      left.length > 0
        ? [
            [COMMA, 0.9],
            [CLOSE, 0.07],
          ]
        : [
            [CLOSE, 0.9],
            [COMMA, 0.07],
          ],
    )
  if (last === CLOSE) return spread([[END, 0.95]])
  return spread([
    [PROSE, 0.5],
    [END, 0.45],
  ])
}

const tokenizer: Tokenizer = {
  vocabSize: V,
  encode: () => [],
  decode: (ids) => callText(ids),
  bosId: END,
  eosId: END,
}

const rows = (tokens: TokenBatch): number[][] =>
  Array.isArray(tokens) ? tokens.map((r) => [...r]) : (toArray(tokens as Value) as number[][])

/** The scripted model for one request, in the engine's language-model contract (each row starts with the end token). */
export function weatherModel(request: WeatherRequest): LanguageModel<number[]> {
  const score = (row: readonly number[], from: number): number[][] =>
    row.slice(from).map((_, k) => nextProbabilities(request, row.slice(1, from + k + 1)).map((p) => Math.log(p)))
  return {
    tokenizer,
    vocabSize: V,
    logits: (tokens) => tensor(rows(tokens).map((row) => score(row, 0))),
    initCache: () => [],
    step: (tokens, fed) => {
      const all = [...fed, ...(rows(tokens)[0] ?? [])]
      return { logits: tensor([score(all, fed.length)]), cache: all }
    },
  }
}

/** The text of a call, spaced as JSON is usually printed. */
export function callText(ids: readonly number[]): string {
  return ids
    .filter((i) => i !== END)
    .map((i) => (i === COLON ? ': ' : i === COMMA ? ', ' : i === PROSE ? '…' : (CALL_TOKENS[i] ?? '')))
    .join('')
}

/** The host's check of a finished call: does it parse, and does it satisfy the schema. */
export interface ArgumentCheck {
  readonly parses: boolean
  readonly valid: boolean
  readonly errors: readonly string[]
  readonly arguments?: Readonly<Record<string, unknown>>
}

/**
 * Parse a call and validate it against the weather schema: an object with a string `city`, a `unit` from the
 * enumeration, both required and no other keys.
 */
export function checkArguments(ids: readonly number[]): ArgumentCheck {
  let parsed: unknown
  try {
    parsed = JSON.parse(callText(ids))
  } catch {
    return { parses: false, valid: false, errors: ['not JSON: the reply is not a call'] }
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed))
    return { parses: true, valid: false, errors: ['arguments must be an object'] }
  const args = parsed as Record<string, unknown>
  const errors: string[] = []
  for (const key of Object.keys(args)) if (key !== 'city' && key !== 'unit') errors.push(`unexpected argument "${key}"`)
  if (typeof args.city !== 'string') errors.push('missing argument "city"')
  if (args.unit === undefined) errors.push('missing argument "unit"')
  else if (args.unit !== 'celsius' && args.unit !== 'fahrenheit')
    errors.push(`unit "${String(args.unit)}" is not one of "celsius", "fahrenheit"`)
  return { parses: true, valid: errors.length === 0, errors, arguments: args }
}

/** One decoded call with its steps, its check, and the tool result and reply that follow it. */
export interface WeatherTrace {
  readonly generated: readonly number[]
  readonly steps: readonly DecodeStep[]
  readonly check: ArgumentCheck
  readonly toolMessage: string
  readonly reply: string
  /** What the reader should notice about this outcome. */
  readonly note: string
}

/** The tool's reading for Cork: 14 degrees Celsius. */
const CORK_CELSIUS = 14

/**
 * Decode the call for a request greedily, with or without the schema mask, then run the host's check and write the
 * tool message and the model's reply.
 */
export function weatherTrace(request: WeatherRequest, masked: boolean): WeatherTrace {
  const r = generate(weatherModel(request), [END], {
    maxNewTokens: 16,
    eosId: END,
    recordDistributions: true,
    ...(masked ? { constraint: callConstraint } : {}),
  })
  const check = checkArguments(r.generated)
  const unit = check.arguments?.unit
  const reading = unit === 'fahrenheit' ? `${(CORK_CELSIUS * 9) / 5 + 32}` : `${CORK_CELSIUS}`
  const toolMessage = check.valid
    ? `{"temperature": ${reading}, "unit": "${String(unit)}"}`
    : `error: ${check.errors.join('; ')}`
  const symbol = unit === 'fahrenheit' ? '°F' : '°C'
  if (!check.valid)
    return {
      generated: r.generated,
      steps: r.steps ?? [],
      check,
      toolMessage,
      reply: '(none yet: the error goes back to the model, which calls again)',
      note: 'The host rejected the call, so the loop costs another model call.',
    }
  const kelvin = request.id === 'kelvin'
  const reply = kelvin
    ? `It is ${reading} ${symbol} in Cork, which is ${(CORK_CELSIUS + 273.15).toFixed(2)} K.`
    : `It is ${reading} ${symbol} in Cork.`
  const note =
    request.id === 'tomorrow'
      ? 'Valid but wrong: the schema has no date, the mask dropped it, and the reply describes today.'
      : kelvin
        ? 'The mask forced a supported unit, and the model converted the reading in its reply.'
        : 'The call matches the schema with or without the mask.'
  return { generated: r.generated, steps: r.steps ?? [], check, toolMessage, reply, note }
}

/** Which tokens the schema allows after a prefix (all false once the prefix has left the schema). */
export function allowedTokens(prefix: readonly number[]): boolean[] {
  const allowed = callConstraint(prefix)
  if (Array.isArray(allowed)) return [...(allowed as readonly boolean[])]
  const set = allowed as ReadonlySet<number>
  return CALL_TOKENS.map((_, i) => set.has(i))
}
