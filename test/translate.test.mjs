import { test } from 'node:test'
import assert from 'node:assert/strict'
import { textOf, modeFor, effortFor, renderTranscript, renderDelta, fairBlockCaps, byteLen, jsonTextBytes, capText, capTail, UPSTREAM_TEXT_LIMIT } from '../lib/translate.mjs'

test('textOf handles strings, parts arrays, and junk', () => {
  assert.equal(textOf('hi'), 'hi')
  assert.equal(textOf([{ type: 'text', text: 'a' }, { type: 'text', text: 'b' }]), 'a\nb')
  assert.equal(textOf(null), '')
  assert.equal(textOf([{ type: 'image_url', image_url: { url: 'x' } }]), '[image omitted]')
  assert.equal(textOf(42), '42')
})

test('textOf understands Anthropic/Responses-style content parts', () => {
  // Responses API spellings
  assert.equal(textOf([{ type: 'input_text', text: 'hello' }]), 'hello')
  assert.equal(textOf([{ type: 'output_text', text: 'world' }]), 'world')
  // Anthropic tool blocks inside content arrays
  assert.equal(textOf([{ type: 'tool_result', content: 'tool output' }]), 'tool output')
  assert.equal(
    textOf([{ type: 'tool_result', content: [{ type: 'text', text: 'nested' }] }]),
    'nested',
  )
  assert.equal(
    textOf([{ type: 'tool_use', name: 'Read', input: { path: '/a' } }]),
    '[called tool Read({"path":"/a"})]',
  )
  // reasoning blocks contribute nothing
  assert.equal(
    textOf([{ type: 'thinking', thinking: 'secret' }, { type: 'text', text: 'answer' }]),
    'answer',
  )
})

test('modeFor maps model ids to agent modes', () => {
  assert.equal(modeFor('fast'), 'fast')
  assert.equal(modeFor('balanced'), 'balanced')
  assert.equal(modeFor('smart'), 'smart')
  assert.equal(modeFor('advanced'), 'advanced')
  assert.equal(modeFor('provider/fast'), 'fast')
  assert.equal(modeFor('AWS Quick Smart'), 'smart')
  assert.equal(modeFor('gpt-5'), 'smart') // unknown → default
  assert.equal(modeFor(undefined), 'smart')
  assert.equal(modeFor(''), 'smart')
})

test('effortFor maps header/body spellings to quick levels', () => {
  assert.equal(effortFor('high', {}), 'high')
  assert.equal(effortFor(undefined, { reasoning_effort: 'low' }), 'low')
  assert.equal(effortFor(undefined, { thinking_effort: 'max' }), 'high')
  assert.equal(effortFor('xhigh', {}), 'high')
  assert.equal(effortFor('none', {}), 'off')
  assert.equal(effortFor('bogus', {}), undefined)
  assert.equal(effortFor(undefined, {}), undefined)
})

test('renderTranscript: system + history + raw final user turn', () => {
  const messages = [
    { role: 'user', content: 'first' },
    { role: 'assistant', content: 'reply one' },
    { role: 'user', content: 'second' },
  ]
  const out = renderTranscript(messages, 'be terse')
  assert.ok(out.includes('[system instructions]\nbe terse'))
  assert.ok(out.includes('[conversation so far]'))
  assert.ok(out.includes('user: first'))
  assert.ok(out.includes('assistant: reply one'))
  // last user message goes in raw, no role prefix
  assert.ok(out.endsWith('\n\nsecond'))
  assert.ok(!out.includes('user: second'))
})

test('renderTranscript without system/history is just the user text', () => {
  assert.equal(renderTranscript([{ role: 'user', content: 'hello' }], ''), 'hello')
})

test('renderDelta renders only new user/tool content', () => {
  const delta = [
    { role: 'user', content: 'next question' },
    { role: 'tool', tool_call_id: 'c1', name: 'read', content: 'file body' },
  ]
  const out = renderDelta(delta)
  assert.ok(out.includes('next question'))
  assert.ok(out.includes('[tool_result read c1]'))
  assert.ok(out.includes('file body'))
})

test('capText truncates by bytes with marker and respects budget', () => {
  const s = 'x'.repeat(10 * 1024)
  const out = capText(s, 4096)
  assert.ok(byteLen(out) <= 4096)
  assert.ok(out.endsWith('[truncated]'))
  assert.equal(capText('short', 4096), 'short')
  // multi-byte chars: byte budget must hold even for CJK
  const cjk = capText('汉'.repeat(5000), 4096)
  assert.ok(byteLen(cjk) <= 4096)
  assert.ok(cjk.includes('truncated'))
  // surrogate pairs stay intact even under JSON byte measurement
  assert.equal(capText('😀aaa', 4, jsonTextBytes), '😀')
})

test('capTail preserves tail, handles surrogates, and stays fast on huge inputs', () => {
  assert.equal(capTail('short', 4096), 'short')
  const tail = 'FINAL_TAIL_MARKER'
  const out = capTail('x'.repeat(10 * 1024) + tail, 4096)
  assert.ok(byteLen(out) <= 4096)
  assert.ok(out.startsWith('…[truncated]\n'))
  assert.ok(out.endsWith(tail))

  // CJK and surrogate pairs: stay within budget and never split a surrogate pair
  const brokenSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
  const emojiOut = capTail('😀'.repeat(5000) + '🎉END', 4096, jsonTextBytes)
  assert.ok(jsonTextBytes(emojiOut) <= 4096)
  assert.ok(emojiOut.endsWith('🎉END'))
  assert.ok(!brokenSurrogate.test(emojiOut))
  // Edge case where naive binary search on jsonTextBytes can skip a fitting emoji
  assert.equal(capTail('aaa😀', 4, jsonTextBytes), '😀')
  assert.equal(capTail('hello world 1234567890', 10), '1234567890')
  assert.equal(capTail('anything', 0), '')

  // Performance regression: O(N log N) instead of quadratic O(N^2) on huge turns
  const hugeAscii = 'a'.repeat(200 * 1024) + '\n' + tail
  const hugeCjk = '汉'.repeat(40 * 1024) + '\n中文尾标'
  const t0 = performance.now()
  const cappedAscii = capTail(hugeAscii, UPSTREAM_TEXT_LIMIT, jsonTextBytes)
  const cappedCjk = capTail(hugeCjk, UPSTREAM_TEXT_LIMIT, jsonTextBytes)
  const elapsedMs = performance.now() - t0
  assert.ok(jsonTextBytes(cappedAscii) <= UPSTREAM_TEXT_LIMIT)
  assert.ok(cappedAscii.endsWith(tail))
  assert.ok(jsonTextBytes(cappedCjk) <= UPSTREAM_TEXT_LIMIT)
  assert.ok(cappedCjk.endsWith('中文尾标'))
  assert.ok(elapsedMs < 500, `capTail took too long on huge inputs: ${elapsedMs.toFixed(1)}ms`)
})

test('renderTranscript drops oldest history first, keeps final user turn', () => {
  const messages = [
    { role: 'user', content: 'OLD-QUESTION-' + 'a'.repeat(3000) },
    { role: 'assistant', content: 'OLD-ANSWER-' + 'b'.repeat(3000) },
    { role: 'user', content: 'RECENT-' + 'c'.repeat(2000) },
    { role: 'assistant', content: 'RECENT-ANSWER-' + 'd'.repeat(2000) },
    { role: 'user', content: 'FINAL-QUESTION' },
  ]
  const stats = {}
  const out = renderTranscript(messages, 'sys', { maxBytes: 8000, stats })
  assert.ok(stats.truncated)
  assert.ok(out.endsWith('FINAL-QUESTION')) // current turn never dropped
  assert.ok(!out.includes('OLD-QUESTION')) // oldest dropped
  assert.ok(out.includes('RECENT-QUESTION') || out.includes('RECENT-ANSWER') || out.includes('recent'))
  assert.ok(out.includes('earlier message(s) omitted'))
  assert.ok(byteLen(out) <= 8000)
})

test('renderTranscript keeps the newest user turn whole and caps the system prompt', () => {
  const user = 'u'.repeat(30 * 1024)
  const messages = [{ role: 'user', content: user }]
  const stats = {}
  const out = renderTranscript(messages, 's'.repeat(40 * 1024), { maxBytes: UPSTREAM_TEXT_LIMIT, stats })
  assert.ok(stats.truncated) // system prompt was capped to make room
  assert.ok(byteLen(out) <= UPSTREAM_TEXT_LIMIT)
  assert.ok(out.includes(user)) // the current request is preserved whole (not clipped to 20KB)
  assert.ok(out.endsWith(user)) // and it is the tail the model reads last
})

test('renderDelta caps oversized tool results per block', () => {
  const delta = [
    { role: 'tool', tool_call_id: 'c1', name: 'read', content: 'F'.repeat(30 * 1024) },
    { role: 'user', content: 'next' },
  ]
  const stats = {}
  const out = renderDelta(delta, { stats })
  assert.ok(stats.truncated)
  assert.ok(out.includes('[tool_result read c1]'))
  assert.ok(out.includes('next'))
  assert.ok(byteLen(out) < 20 * 1024) // 16KB cap + small user msg
})

test('renderDelta enforces total byte budget across blocks', () => {
  const delta = [
    { role: 'tool', tool_call_id: 'c1', name: 'a', content: 'A'.repeat(10 * 1024) },
    { role: 'tool', tool_call_id: 'c2', name: 'b', content: 'B'.repeat(10 * 1024) },
    { role: 'tool', tool_call_id: 'c3', name: 'c', content: 'C'.repeat(10 * 1024) },
    { role: 'user', content: 'final question' },
  ]
  const stats = {}
  const out = renderDelta(delta, { maxBytes: 20 * 1024, stats })
  assert.ok(stats.truncated)
  assert.ok(byteLen(out) <= 20 * 1024 + 64) // + marker overhead
  assert.ok(out.includes('final question')) // newest block always kept
  assert.ok(out.includes('earlier message(s) omitted'))
  assert.ok(!out.includes('[tool_result a c1]')) // oldest dropped
})

test('fairBlockCaps water-fills full frame budget across single and parallel tool results', () => {
  // Single 52KB file fits inside 58KB budget without any 48KB ceiling.
  const one = [{ role: 'tool', tool_call_id: 'c1', name: 'read', content: 'A'.repeat(52 * 1024) }]
  const capsOne = fairBlockCaps(one, 58 * 1024)
  assert.ok(capsOne.toolResultCap >= 52 * 1024)

  // Two parallel 25KB files both fit completely untruncated inside 58KB.
  const twoFit = [
    { role: 'tool', tool_call_id: 'c1', name: 'read', content: 'A'.repeat(25 * 1024) },
    { role: 'tool', tool_call_id: 'c2', name: 'read', content: 'B'.repeat(25 * 1024) },
  ]
  const capsTwoFit = fairBlockCaps(twoFit, 58 * 1024)
  const outTwoFit = renderDelta(twoFit, { maxBytes: 58 * 1024, ...capsTwoFit })
  assert.ok(outTwoFit.includes('A'.repeat(25 * 1024)))
  assert.ok(outTwoFit.includes('B'.repeat(25 * 1024)))
  assert.ok(!outTwoFit.includes('[truncated]'))

  // One tiny 2KB + one huge 70KB: tiny keeps full 2KB, huge gets ~56KB instead of 29KB or 16KB.
  const skewed = [
    { role: 'tool', tool_call_id: 'c1', name: 'read', content: 'S'.repeat(2 * 1024) },
    { role: 'tool', tool_call_id: 'c2', name: 'read', content: 'L'.repeat(70 * 1024) },
  ]
  const capsSkew = fairBlockCaps(skewed, 58 * 1024)
  assert.ok(capsSkew.toolResultCap > 54 * 1024 && capsSkew.toolResultCap < 57 * 1024)

  // Two parallel 35KB files inside 58KB: each gets ~29KB instead of 16KB, and both survive.
  const twoBig = [
    { role: 'tool', tool_call_id: 'c1', name: 'read', content: 'X'.repeat(35 * 1024) },
    { role: 'tool', tool_call_id: 'c2', name: 'read', content: 'Y'.repeat(35 * 1024) },
  ]
  const capsTwoBig = fairBlockCaps(twoBig, 58 * 1024)
  assert.ok(capsTwoBig.toolResultCap > 28 * 1024 && capsTwoBig.toolResultCap < 30 * 1024)
  const stats = {}
  const outTwoBig = renderDelta(twoBig, { maxBytes: 58 * 1024, stats, ...capsTwoBig })
  assert.ok(stats.truncated)
  assert.ok(byteLen(outTwoBig) <= 58 * 1024)
  assert.ok(outTwoBig.includes('[tool_result read c1]'))
  assert.ok(outTwoBig.includes('[tool_result read c2]'))
})

test('fairBlockCaps prioritizes user question over earlier tool results and keeps dense parallel results', () => {
  // 30KB budget with 40KB tool_result + 20KB user question: user stays 100% intact,
  // earlier tool_result gets the remaining ~10KB instead of cutting both to ~15KB.
  const question = 'Q'.repeat(20 * 1024)
  const mixed = [
    { role: 'tool', tool_call_id: 'c1', name: 'read', content: 'T'.repeat(40 * 1024) },
    { role: 'user', content: question },
  ]
  const capsMixed = fairBlockCaps(mixed, 30 * 1024)
  const mixedStats = {}
  const outMixed = renderDelta(mixed, { maxBytes: 30 * 1024, stats: mixedStats, ...capsMixed })
  assert.ok(mixedStats.truncated)
  assert.ok(byteLen(outMixed) <= 30 * 1024)
  assert.ok(outMixed.includes(question), 'user question must stay untruncated')
  assert.ok(outMixed.includes('[tool_result read c1]'), 'earlier tool_result keeps remaining ~10KB')
  assert.ok(capsMixed.toolResultCap > 9 * 1024 && capsMixed.toolResultCap < 11 * 1024)

  // 30 × 5KB tool results in 20KB budget: all 30 survive (~650B each) instead of dropping 11.
  const many = Array.from({ length: 30 }, (_, i) => ({
    role: 'tool', tool_call_id: `c${i}`, name: 'read', content: `R${i}_` + 'Z'.repeat(5 * 1024),
  }))
  const capsMany = fairBlockCaps(many, 20 * 1024)
  const manyStats = {}
  const outMany = renderDelta(many, { maxBytes: 20 * 1024, stats: manyStats, ...capsMany })
  assert.ok(manyStats.truncated)
  assert.ok(byteLen(outMany) <= 20 * 1024)
  assert.ok(!outMany.includes('earlier message(s) omitted'))
  for (let i = 0; i < 30; i++) {
    assert.ok(outMany.includes(`[tool_result read c${i}]`), `tool_result c${i} should be preserved`)
  }
})

test('renderDelta preserves the tail question of an oversized follow-up user turn', () => {
  const ask = 'FOLLOWUP_FINAL_ASK_MARKER'
  const hugeFollowup = 'B'.repeat(70 * 1024) + '\n\n' + ask
  const delta = [{ role: 'user', content: hugeFollowup }]
  const caps = fairBlockCaps(delta, 58 * 1024)
  const stats = {}
  const out = renderDelta(delta, { maxBytes: 58 * 1024, stats, ...caps })
  assert.ok(stats.truncated)
  assert.ok(byteLen(out) <= 58 * 1024)
  assert.ok(out.includes('[truncated]'))
  assert.ok(out.endsWith(ask), 'follow-up tail question must survive on reused threads')

  // Also preserves tail when called directly without fairBlockCaps under a tighter budget
  const directStats = {}
  const directOut = renderDelta(delta, { maxBytes: 4096, stats: directStats })
  assert.ok(directStats.truncated)
  assert.ok(byteLen(directOut) <= 4096)
  assert.ok(directOut.endsWith(ask))

  // Preceded by an older tool result: follow-up user tail still wins
  const withTool = [
    { role: 'tool', tool_call_id: 'c1', name: 'read', content: 'T'.repeat(30 * 1024) },
    { role: 'user', content: hugeFollowup },
  ]
  const withToolCaps = fairBlockCaps(withTool, 58 * 1024)
  const withToolStats = {}
  const withToolOut = renderDelta(withTool, { maxBytes: 58 * 1024, stats: withToolStats, ...withToolCaps })
  assert.ok(withToolStats.truncated)
  assert.ok(byteLen(withToolOut) <= 58 * 1024)
  assert.ok(withToolOut.endsWith(ask))
})

test('tail preservation clips a leading instruction placed before an oversized document (documented trade-off)', () => {
  const leadingInstruction = '总结以下内容：'
  const tailMarker = 'DOC_TAIL_END_MARKER'
  const prompt = `${leadingInstruction}\n${'D'.repeat(80 * 1024)}\n${tailMarker}`

  const freshStats = {}
  const freshOut = renderTranscript([{ role: 'user', content: prompt }], '', { maxBytes: 58 * 1024, stats: freshStats })
  assert.ok(freshStats.truncated)
  assert.ok(byteLen(freshOut) <= 58 * 1024)
  assert.ok(!freshOut.includes(leadingInstruction))
  assert.ok(freshOut.endsWith(tailMarker))

  const delta = [{ role: 'user', content: prompt }]
  const deltaCaps = fairBlockCaps(delta, 58 * 1024)
  const deltaStats = {}
  const deltaOut = renderDelta(delta, { maxBytes: 58 * 1024, stats: deltaStats, ...deltaCaps })
  assert.ok(deltaStats.truncated)
  assert.ok(byteLen(deltaOut) <= 58 * 1024)
  assert.ok(!deltaOut.includes(leadingInstruction))
  assert.ok(deltaOut.endsWith(tailMarker))
})
