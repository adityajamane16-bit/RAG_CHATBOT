/**
 * TraceRAG Studio — Lightweight Chatbot Components & Markdown Renderers
 */

const Components = {
  /**
   * Replaces raw citations like [filename, p. X] with clean clickable pills
   */
  formatCitations(text) {
    if (!text) return "";
    return text.replace(/\[([^\]]+?,\s*p\.\s*\d+)\]/g, (match, citationContent) => {
      const parts = citationContent.split(/,\s*p\.\s*/);
      const filename = parts[0]?.trim() || "";
      const page = parts[1]?.trim() || "1";
      return `<button class="citation-pill" onclick="App.showCitationSource('${escapeQuotes(filename)}', '${page}')" title="Source: ${escapeQuotes(filename)} (page ${page})">
        <span class="text-sky-400 opacity-75">#</span>
        <span>${escapeHtml(citationContent)}</span>
      </button>`;
    });
  },

  /**
   * Clean Markdown formatting
   */
  formatMarkdown(text) {
    if (!text) return "";
    let formatted = this.formatCitations(text);
    // Headers
    formatted = formatted.replace(/^### (.*$)/gim, '<h3 class="text-xs font-semibold text-zinc-200 mt-3 mb-1">$1</h3>');
    formatted = formatted.replace(/^## (.*$)/gim, '<h2 class="text-sm font-semibold text-white mt-4 mb-1.5 pb-1 border-b border-zinc-800">$1</h2>');
    formatted = formatted.replace(/^# (.*$)/gim, '<h1 class="text-base font-bold text-white mt-4 mb-2">$1</h1>');
    // Bold
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong class="text-zinc-100 font-semibold">$1</strong>');
    // Bullet lists
    formatted = formatted.replace(/^\s*-\s+(.*$)/gim, '<li class="ml-4 list-disc text-zinc-300 text-xs leading-relaxed my-0.5">$1</li>');
    // Paragraph spacing
    formatted = formatted.replace(/\n\n/g, '<div class="h-2"></div>');
    return formatted;
  },

  /**
   * Renders a user chat message bubble
   */
  renderUserMessage(query, timestamp) {
    return `
      <div class="chat-message flex justify-end items-start gap-2.5">
        <div class="max-w-[85%] sm:max-w-[75%] rounded-2xl rounded-tr-sm bg-zinc-800 text-zinc-100 px-4 py-2.5 shadow-sm text-sm">
          <p class="whitespace-pre-wrap leading-relaxed">${escapeHtml(query)}</p>
          <div class="text-[10px] font-mono text-zinc-400 text-right mt-1">${timestamp || ''}</div>
        </div>
        <div class="w-7 h-7 rounded-full bg-zinc-700 border border-zinc-600 flex items-center justify-center text-xs font-medium text-zinc-200 flex-shrink-0 mt-0.5">
          U
        </div>
      </div>
    `;
  },

  /**
   * Renders an assistant response with citations, conflict note, and collapsible sources
   */
  renderAssistantMessage(result, msgId) {
    const formattedAnswer = this.formatMarkdown(result.answer);
    const chunks = result.retrieved_chunks || [];
    const executionTime = result.execution_time_ms ? `${(result.execution_time_ms / 1000).toFixed(2)}s` : '1.2s';
    const mode = result.mode === 'live_gemini' ? (App.state.model || 'Gemini 3.8 Flash') : 'Simulator';

    // Conflict Callout if detected
    let conflictHtml = '';
    if (result.contradictions && result.contradictions.detected) {
      conflictHtml = `
        <div class="conflict-callout mb-3">
          <div class="flex items-center gap-1.5 font-semibold text-amber-300 mb-1">
            <svg class="w-4 h-4 text-amber-400 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>
            <span>Notice: Conflicting Information Across Documents</span>
          </div>
          <p class="text-[11px] text-amber-200/90 leading-relaxed">${escapeHtml(result.contradictions.summary || 'Discrepancies noted in source chunks.')}</p>
        </div>
      `;
    }

    // Collapsible Sources Dropdown (Top 3 Chunks)
    let sourcesHtml = '';
    if (chunks.length > 0) {
      sourcesHtml = `
        <div class="mt-3 pt-2.5 border-t border-zinc-800/80">
          <button onclick="App.toggleSources('${msgId}')" class="flex items-center gap-1.5 text-xs font-mono text-zinc-400 hover:text-zinc-200 transition-colors">
            <svg id="sourcesIcon-${msgId}" class="w-3.5 h-3.5 transition-transform" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5l7 7-7 7"></path></svg>
            <span>Retrieved Sources (${chunks.length} chunks • k=3)</span>
          </button>
          
          <div id="sourcesContent-${msgId}" class="hidden mt-2.5 space-y-2">
            ${chunks.map((c, i) => `
              <div class="p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/80 text-xs font-mono">
                <div class="flex items-center justify-between text-[11px] text-zinc-400 mb-1">
                  <span class="text-sky-400 font-medium truncate max-w-[240px]">${escapeHtml(c.filename)}</span>
                  <span class="text-zinc-500">Page ${c.page_number}</span>
                </div>
                <p class="text-zinc-300 text-[11px] leading-relaxed line-clamp-3 hover:line-clamp-none transition-all">
                  ${escapeHtml(c.text)}
                </p>
              </div>
            `).join('')}
          </div>
        </div>
      `;
    }

    return `
      <div class="chat-message flex justify-start items-start gap-2.5">
        <div class="w-7 h-7 rounded-full bg-sky-500/10 border border-sky-500/30 flex items-center justify-center text-xs font-bold text-sky-400 flex-shrink-0 mt-0.5">
          TR
        </div>
        <div class="max-w-[92%] sm:max-w-[85%] rounded-2xl rounded-tl-sm bg-surface border border-borderSubtle p-4 shadow-md text-sm text-zinc-200">
          ${conflictHtml}
          <div class="markdown-body leading-relaxed">
            ${formattedAnswer}
          </div>
          ${sourcesHtml}
          
          <div class="flex items-center justify-between pt-2.5 mt-3 border-t border-zinc-800/60 text-[10px] font-mono text-zinc-500">
            <span class="flex items-center gap-1.5">
              <span>⚡ ${executionTime}</span>
              <span>•</span>
              <span>${escapeHtml(mode)}</span>
            </span>
            <button onclick="App.copyMessage(this)" class="hover:text-zinc-300 transition-colors">Copy</button>
          </div>
        </div>
      </div>
    `;
  }
};

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function escapeQuotes(str) {
  if (!str) return '';
  return String(str).replace(/'/g, "\\'").replace(/"/g, '\\"');
}
