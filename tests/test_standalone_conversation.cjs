const assert = require('node:assert/strict');
const { test } = require('node:test');
const { isScoped, messagesFor, readStream } = require('../public/conversation-state.js');
const user = content => ({ role: 'user', content });
const assistant = (content, status = 'complete') => ({ role: 'assistant', content, status });
const session = messages => ({ shell: 'ap', tier: 'freeos', messages });
function body(text, step = 7) {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += step) controller.enqueue(bytes.slice(i, i + step));
      controller.close();
    },
  });
}

test('history stays within the API limit and keeps complete recent pairs', () => {
  const history = [];
  for (let i = 0; i < 30; i++) history.push(user(`u${i}`), assistant(`a${i}`));
  history.push(user('latest'));
  const result = messagesFor(session(history), 'ap', 'freeos');
  assert.equal(result.length, 23);
  assert.deepEqual(result[0], user('u19'));
  assert.deepEqual(result.at(-1), user('latest'));
  assert.ok(result.every(message => Object.keys(message).length === 2));
});

test('shell or tier mismatch and unscoped legacy history cannot be sent', () => {
  const saved = session([user('hello')]);
  assert.equal(isScoped(saved, 'ap', 'freeos'), true);
  for (const [shell, tier] of [['sprout', 'freeos'], ['ap', 'founderos']]) {
    assert.throws(() => messagesFor(saved, shell, tier), /view-only/);
  }
  assert.throws(() => messagesFor({ messages: saved.messages }, 'ap', 'freeos'), /view-only/);
});

test('failed and interrupted answers never enter later model context', () => {
  const saved = session([
    user('first'), assistant('failed', 'error'),
    user('second'), assistant('partial', 'stopped'),
    user('third'), assistant('complete answer'), user('latest'),
  ]);
  assert.deepEqual(messagesFor(saved, 'ap', 'freeos'),
    [user('third'), { role: 'assistant', content: 'complete answer' }, user('latest')]);
});

test('a missing current user turn is rejected', () => {
  assert.throws(() => messagesFor(session([assistant('answer')]), 'ap', 'freeos'), /new message/);
});

test('SSE handles split UTF-8, CRLF and a final done without blank line', async () => {
  const events = [];
  await readStream(body('event: token\r\ndata: {"token":"café ☀"}\r\n\r\nevent: done\r\ndata: {"latency_ms":2}', 1),
    (event, data) => events.push([event, data]));
  assert.deepEqual(events, [['token', { token: 'café ☀' }], ['done', { latency_ms: 2 }]]);
});

test('truncated SSE is not accepted as a completed answer', async () => {
  await assert.rejects(readStream(body('event: token\ndata: {"token":"partial"}\n\n'), () => {}),
    /before the reply finished/);
});

test('explicit server stream errors remain failures', async () => {
  await assert.rejects(readStream(body('event: error\ndata: {"message":"Please reconnect"}\n\n'), () => {}),
    /Please reconnect/);
});

test('malformed SSE data fails rather than quietly completing', async () => {
  await assert.rejects(readStream(body('event: token\ndata: not-json\n\n'), () => {}), /invalid stream event/);
});

test('done is terminal and cancels the reader without waiting for EOF', async () => {
  let canceled = false;
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('event: done\ndata: {}\n\n'));
    },
    cancel() { canceled = true; },
  });
  assert.equal(await readStream(stream, () => {}), true);
  assert.equal(canceled, true);
});
