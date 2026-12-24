/* Shared, model-free rules for the standalone evaluator's browser state. */
(() => {
  'use strict';

  function isScoped(session, shell, tier) {
    return Boolean(session && session.shell === shell && session.tier === tier);
  }

  function messagesFor(session, shell, tier) {
    if (!isScoped(session, shell, tier)) {
      throw new Error('This saved chat is view-only. Choose New chat to continue.');
    }
    const messages = session.messages;
    const latest = messages[messages.length - 1];
    if (!latest || latest.role !== 'user' || !latest.content.trim()) {
      throw new Error('A new message is required.');
    }
    // Send only completed pairs from this scope, plus the current user turn.
    // Failed/stopped UI notices are not model answers. The API permits 24
    // messages; 11 complete pairs plus the current user require at most 23.
    const pairs = [];
    let pending = null;
    for (const message of messages.slice(0, -1)) {
      if (message.role === 'user') pending = message;
      else if (message.role === 'assistant') {
        if (pending && (!message.status || message.status === 'complete') && message.content.trim()) {
          pairs.push([pending, message]);
        }
        pending = null;
      }
    }
    return [...pairs.slice(-11).flat(), latest].map(({ role, content }) => ({ role, content }));
  }

  function parseSseBlock(block) {
    let event = 'message';
    const data = [];
    block.split(/\r?\n/).forEach(line => {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      if (line.startsWith('data:')) data.push(line.slice(5).trimStart());
    });
    if (!data.length) return null;
    let payload;
    try { payload = JSON.parse(data.join('\n')); } catch (_) {
      throw new Error('The service sent an invalid stream event. Please try again.');
    }
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
      throw new Error('The service sent an invalid stream event. Please try again.');
    }
    return { event, data: payload };
  }

  async function readStream(body, onEvent) {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    function deliver(block) {
      const parsed = parseSseBlock(block);
      if (!parsed) return false;
      onEvent(parsed.event, parsed.data);
      if (parsed.event === 'error') throw new Error(parsed.data.message || 'Native model streaming failed.');
      return parsed.event === 'done';
    }
    try {
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() || '';
        for (const block of blocks) {
          if (deliver(block)) return true;
        }
        if (done) {
          if (buffer.trim() && deliver(buffer.trim())) return true;
          throw new Error('The connection ended before the reply finished. Please try again.');
        }
      }
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }

  const api = { isScoped, messagesFor, parseSseBlock, readStream };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else globalThis.AerynzaConversation = api;
})();
