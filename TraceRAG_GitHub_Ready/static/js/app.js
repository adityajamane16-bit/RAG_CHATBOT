/**
 * TraceRAG — Fast Document Chatbot (k=3)
 * Main Frontend Application Script
 */

const App = {
  state: {
    messages: [],
    documents: [],
    apiKey: localStorage.getItem('tracerag_api_key') || '',
    model: localStorage.getItem('tracerag_model') || 'gemini-2.5-flash',
    isLoading: false,
    drawerOpen: false
  },

  init() {
    this.bindEvents();
    this.fetchStatus();
    this.fetchDocuments();
    this.updateModelPill();
  },

  bindEvents() {
    // Textarea input auto-grow and keyboard shortcuts
    const chatInput = document.getElementById('chatInput');
    if (chatInput) {
      chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          this.handleSend();
        }
      });

      chatInput.addEventListener('input', () => {
        chatInput.style.height = 'auto';
        chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + 'px';
      });
    }

    // Chat file attachment
    const chatFileInput = document.getElementById('chatFileInput');
    if (chatFileInput) {
      chatFileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length) {
          this.handleFileUpload(e.target.files);
          chatFileInput.value = '';
        }
      });
    }

    // Welcome drop zone file attachment
    const welcomeFileInput = document.getElementById('welcomeFileInput');
    const welcomeDropZone = document.getElementById('welcomeDropZone');
    if (welcomeDropZone && welcomeFileInput) {
      welcomeDropZone.addEventListener('click', () => welcomeFileInput.click());
      welcomeFileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length) {
          this.handleFileUpload(e.target.files);
          welcomeFileInput.value = '';
        }
      });
    }

    // Global drag & drop file upload overlay
    const overlay = document.getElementById('dragDropOverlay');
    let dragCounter = 0;

    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragCounter++;
      if (overlay) overlay.classList.remove('hidden');
    });

    window.addEventListener('dragleave', (e) => {
      e.preventDefault();
      dragCounter--;
      if (dragCounter <= 0 && overlay) {
        overlay.classList.add('hidden');
        dragCounter = 0;
      }
    });

    window.addEventListener('dragover', (e) => {
      e.preventDefault();
    });

    window.addEventListener('drop', (e) => {
      e.preventDefault();
      dragCounter = 0;
      if (overlay) overlay.classList.add('hidden');
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        this.handleFileUpload(e.dataTransfer.files);
      }
    });
  },

  async fetchStatus() {
    try {
      const res = await fetch('/api/status');
      const data = await res.json();
      this.updateStatusUI(data);
    } catch (e) {
      console.warn('Could not fetch status:', e);
    }
  },

  updateStatusUI(data) {
    const text = document.getElementById('modelNameText');
    if (text) {
      text.innerText = data.live_gemini ? this.state.model : 'Simulator Mode';
    }
    const pill = document.getElementById('modelPill');
    if (pill) {
      const dot = pill.querySelector('span');
      if (dot) {
        dot.className = data.live_gemini ? 'w-1.5 h-1.5 rounded-full bg-emerald-400' : 'w-1.5 h-1.5 rounded-full bg-zinc-500';
      }
    }
  },

  updateModelPill() {
    const text = document.getElementById('modelNameText');
    if (text) text.innerText = this.state.model;
    const modalSelect = document.getElementById('modalModelSelector');
    if (modalSelect) modalSelect.value = this.state.model;
    const keyInput = document.getElementById('apiKeyInput');
    if (keyInput) keyInput.value = this.state.apiKey;
  },

  async fetchDocuments() {
    try {
      const res = await fetch('/api/documents');
      const docs = await res.json();
      this.state.documents = docs || [];
      this.renderDocumentsDrawer();
    } catch (e) {
      console.error('Failed to fetch documents:', e);
    }
  },

  renderDocumentsDrawer() {
    const countBtn = document.getElementById('filesCountBtn');
    if (countBtn) countBtn.innerText = `Files (${this.state.documents.length})`;

    const summary = document.getElementById('drawerDocSummary');
    if (summary) {
      const totalChunks = this.state.documents.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
      summary.innerText = `${this.state.documents.length} source file(s) • ${totalChunks} indexed chunks`;
    }

    const container = document.getElementById('drawerDocumentsList');
    if (!container) return;

    if (!this.state.documents.length) {
      container.innerHTML = `
        <div class="text-center py-8 text-zinc-500 text-xs font-mono">
          <p class="mb-1">No documents indexed</p>
          <p class="text-[10px] text-zinc-600">Upload PDF/TXT/MD files or load samples</p>
        </div>
      `;
      return;
    }

    container.innerHTML = this.state.documents.map(doc => {
      let extBadge = '<span class="text-zinc-400 bg-zinc-800 px-1 py-0.2 rounded font-mono text-[9px]">TXT</span>';
      if (doc.file_type === 'PDF') extBadge = '<span class="text-rose-400 bg-rose-500/10 px-1.5 py-0.5 rounded font-mono text-[9px] border border-rose-500/30">PDF</span>';
      else if (doc.file_type === 'MD') extBadge = '<span class="text-sky-400 bg-sky-500/10 px-1.5 py-0.5 rounded font-mono text-[9px] border border-sky-500/30">MD</span>';

      return `
        <div class="flex items-center justify-between p-2.5 rounded-lg bg-zinc-900 border border-zinc-800 hover:border-zinc-700 transition-colors text-xs font-mono">
          <div class="flex items-center gap-2 min-w-0">
            ${extBadge}
            <div class="truncate">
              <div class="text-zinc-200 truncate" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
              <div class="text-[10px] text-zinc-500">${doc.page_count} pg • ${doc.chunk_count} chunks • ${doc.file_size_kb} KB</div>
            </div>
          </div>
          <button onclick="App.deleteDocument('${doc.doc_id}')" class="p-1 rounded text-zinc-600 hover:text-rose-400 transition-colors ml-2" title="Delete document">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path></svg>
          </button>
        </div>
      `;
    }).join('');
  },

  async handleFileUpload(files) {
    const banner = document.getElementById('uploadingBanner');
    const text = document.getElementById('uploadingText');
    if (banner) banner.classList.remove('hidden');
    if (text) text.innerText = `Uploading and indexing ${files.length} document(s)...`;

    const formData = new FormData();
    for (let i = 0; i < files.length; i++) {
      formData.append('files', files[i]);
    }

    try {
      const res = await fetch('/api/documents/upload', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();
      this.showToast(data.message || `Indexed ${files.length} document(s)`, 'success');
      await this.fetchStatus();
      await this.fetchDocuments();
    } catch (e) {
      this.showToast(`Upload failed: ${e.message}`, 'error');
    } finally {
      if (banner) banner.classList.add('hidden');
    }
  },

  async loadSampleDataset() {
    const banner = document.getElementById('uploadingBanner');
    const text = document.getElementById('uploadingText');
    if (banner) banner.classList.remove('hidden');
    if (text) text.innerText = 'Loading sample conflict documents (Policies & Audited PDFs)...';

    try {
      const res = await fetch('/api/documents/load-samples', { method: 'POST' });
      const data = await res.json();
      this.showToast('Sample conflict documents loaded!', 'success');
      await this.fetchStatus();
      await this.fetchDocuments();
    } catch (e) {
      this.showToast(`Failed loading samples: ${e.message}`, 'error');
    } finally {
      if (banner) banner.classList.add('hidden');
    }
  },

  async deleteDocument(docId) {
    try {
      await fetch(`/api/documents/${docId}`, { method: 'DELETE' });
      this.showToast('Document deleted', 'info');
      await this.fetchStatus();
      await this.fetchDocuments();
    } catch (e) {
      this.showToast(`Error deleting document: ${e.message}`, 'error');
    }
  },

  async clearAllDocuments() {
    if (!confirm('Are you sure you want to clear all indexed documents?')) return;
    try {
      await fetch('/api/documents', { method: 'DELETE' });
      this.showToast('Knowledge base cleared', 'info');
      await this.fetchStatus();
      await this.fetchDocuments();
    } catch (e) {
      this.showToast(`Error: ${e.message}`, 'error');
    }
  },

  askSuggestedQuestion(q) {
    const input = document.getElementById('chatInput');
    if (input) {
      input.value = q;
      this.handleSend();
    }
  },

  async handleSend() {
    const input = document.getElementById('chatInput');
    const query = input ? input.value.trim() : '';
    if (!query || this.state.isLoading) return;

    if (!this.state.documents.length) {
      this.showToast('Please upload documents or click Sample Docs first', 'warning');
      return;
    }

    // Reset input
    input.value = '';
    input.style.height = 'auto';

    // Hide welcome state
    const welcome = document.getElementById('welcomeState');
    if (welcome) welcome.classList.add('hidden');

    const chatContainer = document.getElementById('chatMessages');
    const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    // 1. Append User Message
    chatContainer.insertAdjacentHTML('beforeend', Components.renderUserMessage(query, timestamp));
    this.scrollToBottom();

    // 2. Append Assistant Loading Bubble
    const tempId = 'loading-' + Date.now();
    const loadingHtml = `
      <div id="${tempId}" class="chat-message flex justify-start items-start gap-2.5">
        <div class="w-7 h-7 rounded-full bg-sky-500/10 border border-sky-500/30 flex items-center justify-center text-xs font-bold text-sky-400 flex-shrink-0 mt-0.5">
          TR
        </div>
        <div class="rounded-2xl rounded-tl-sm bg-surface border border-borderSubtle px-4 py-3 shadow-md text-xs font-mono text-zinc-400 flex items-center gap-2">
          <svg class="w-3.5 h-3.5 animate-spin text-sky-400" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"></path></svg>
          <span>Retrieving top 3 chunks and generating answer...</span>
        </div>
      </div>
    `;
    chatContainer.insertAdjacentHTML('beforeend', loadingHtml);
    this.scrollToBottom();

    this.setLoading(true);

    try {
      const payload = {
        query: query,
        top_k: 3,
        fast_mode: true,
        enable_crag: false,
        enable_contradiction_detection: true,
        api_key: this.state.apiKey || null,
        model: this.state.model || 'gemini-2.5-flash'
      };

      const headers = { 'Content-Type': 'application/json' };
      if (this.state.apiKey) {
        headers['X-Gemini-API-Key'] = this.state.apiKey;
      }

      const res = await fetch('/api/query', {
        method: 'POST',
        headers: headers,
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Pipeline error');
      }

      const result = await res.json();

      // Remove loading indicator
      const loader = document.getElementById(tempId);
      if (loader) loader.remove();

      // Append Assistant Message
      const msgId = 'msg-' + Date.now();
      chatContainer.insertAdjacentHTML('beforeend', Components.renderAssistantMessage(result, msgId));
      this.scrollToBottom();

    } catch (e) {
      const loader = document.getElementById(tempId);
      if (loader) loader.remove();

      this.showToast(`Error: ${e.message}`, 'error');
      chatContainer.insertAdjacentHTML('beforeend', `
        <div class="chat-message flex justify-start items-start gap-2.5">
          <div class="w-7 h-7 rounded-full bg-rose-500/10 border border-rose-500/30 flex items-center justify-center text-xs font-bold text-rose-400 flex-shrink-0 mt-0.5">!</div>
          <div class="rounded-2xl bg-surface border border-rose-500/30 p-3 text-xs text-rose-300">
            ${escapeHtml(e.message)}
          </div>
        </div>
      `);
      this.scrollToBottom();
    } finally {
      this.setLoading(false);
    }
  },

  setLoading(isLoading) {
    this.state.isLoading = isLoading;
    const sendBtn = document.getElementById('sendBtn');
    const sendIcon = document.getElementById('sendIcon');
    const spinner = document.getElementById('loadingSpinner');

    if (sendBtn) sendBtn.disabled = isLoading;
    if (sendIcon) sendIcon.classList.toggle('hidden', isLoading);
    if (spinner) spinner.classList.toggle('hidden', !isLoading);
  },

  scrollToBottom() {
    const chat = document.getElementById('chatMessages');
    if (chat) {
      setTimeout(() => {
        window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
      }, 50);
    }
  },

  clearChat() {
    const chat = document.getElementById('chatMessages');
    if (chat) {
      chat.innerHTML = `
        <div id="welcomeState" class="py-12 sm:py-16 text-center max-w-lg mx-auto space-y-6">
          <div class="w-12 h-12 rounded-2xl bg-sky-500/10 border border-sky-500/20 flex items-center justify-center mx-auto text-sky-400">
            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z"></path></svg>
          </div>
          <div>
            <h1 class="text-xl font-semibold text-white tracking-tight">Chat with your documents</h1>
            <p class="text-xs text-zinc-400 mt-1.5 leading-relaxed">
              Upload PDFs, text, or markdown files and ask anything. Answers are grounded with strict citations from the top 3 chunks (k=3).
            </p>
          </div>
          <div id="welcomeDropZone" class="border border-dashed border-zinc-700/80 hover:border-sky-500/50 rounded-xl p-6 text-center cursor-pointer transition-all bg-surface/50 hover:bg-surface group">
            <input type="file" id="welcomeFileInput" multiple accept=".pdf,.txt,.md,.markdown" class="hidden">
            <div class="flex flex-col items-center gap-2">
              <svg class="w-6 h-6 text-zinc-500 group-hover:text-sky-400 transition-colors" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"></path></svg>
              <div class="text-xs font-mono text-zinc-300">
                <span class="text-sky-400 font-semibold underline underline-offset-2">Click to upload</span> or drag and drop files
              </div>
              <p class="text-[11px] text-zinc-500 font-mono">PDF, TXT, MD supported</p>
            </div>
          </div>
        </div>
      `;
      // Re-bind dropzone on welcome
      const welcomeFileInput = document.getElementById('welcomeFileInput');
      const welcomeDropZone = document.getElementById('welcomeDropZone');
      if (welcomeDropZone && welcomeFileInput) {
        welcomeDropZone.addEventListener('click', () => welcomeFileInput.click());
        welcomeFileInput.addEventListener('change', (e) => {
          if (e.target.files && e.target.files.length) {
            this.handleFileUpload(e.target.files);
            welcomeFileInput.value = '';
          }
        });
      }
    }
  },

  toggleSources(msgId) {
    const content = document.getElementById(`sourcesContent-${msgId}`);
    const icon = document.getElementById(`sourcesIcon-${msgId}`);
    if (content) {
      const isHidden = content.classList.contains('hidden');
      content.classList.toggle('hidden', !isHidden);
      if (icon) {
        icon.style.transform = isHidden ? 'rotate(90deg)' : 'rotate(0deg)';
      }
    }
  },

  showCitationSource(filename, page) {
    this.showToast(`Source: ${filename} (page ${page})`, 'info');
  },

  copyMessage(btn) {
    const parent = btn.closest('.markdown-body') || btn.closest('.chat-message');
    if (parent) {
      const text = parent.innerText;
      navigator.clipboard.writeText(text);
      btn.innerText = 'Copied!';
      setTimeout(() => { btn.innerText = 'Copy'; }, 1500);
    }
  },

  toggleFilesDrawer() {
    const drawer = document.getElementById('filesDrawer');
    if (drawer) {
      this.state.drawerOpen = !this.state.drawerOpen;
      drawer.classList.toggle('hidden', !this.state.drawerOpen);
    }
  },

  openSettingsModal() {
    const modal = document.getElementById('settingsModal');
    if (modal) modal.classList.remove('hidden');
    this.updateModelPill();
  },

  closeSettingsModal() {
    const modal = document.getElementById('settingsModal');
    if (modal) modal.classList.add('hidden');
  },

  async testApiKey() {
    const key = document.getElementById('apiKeyInput').value.trim();
    const model = document.getElementById('modalModelSelector').value;
    const resBox = document.getElementById('keyTestResult');
    if (!resBox) return;

    resBox.classList.remove('hidden');
    resBox.innerHTML = '<span class="text-zinc-400">Testing connection to Gemini...</span>';

    try {
      const res = await fetch('/api/settings/test-key', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_key: key, model: model })
      });
      const data = await res.json();
      if (data.valid) {
        resBox.innerHTML = `<span class="text-emerald-400 font-semibold">✓ ${escapeHtml(data.message)}</span>`;
      } else {
        resBox.innerHTML = `<span class="text-rose-400">✗ ${escapeHtml(data.message)}</span>`;
      }
    } catch (e) {
      resBox.innerHTML = `<span class="text-rose-400">Error: ${escapeHtml(e.message)}</span>`;
    }
  },

  saveSettings() {
    const key = document.getElementById('apiKeyInput').value.trim();
    const model = document.getElementById('modalModelSelector').value;
    this.state.apiKey = key;
    this.state.model = model;
    localStorage.setItem('tracerag_api_key', key);
    localStorage.setItem('tracerag_model', model);
    this.updateModelPill();
    this.closeSettingsModal();
    this.showToast(`Saved! Active Model: ${model}`, 'success');
  },

  showToast(msg, type = 'info') {
    const container = document.getElementById('toastContainer');
    if (!container) return;

    let border = 'border-zinc-700 bg-zinc-900 text-zinc-200';
    if (type === 'success') border = 'border-emerald-500/40 bg-zinc-950 text-emerald-300';
    else if (type === 'error') border = 'border-rose-500/40 bg-zinc-950 text-rose-300';
    else if (type === 'warning') border = 'border-amber-500/40 bg-zinc-950 text-amber-300';

    const toast = document.createElement('div');
    toast.className = `p-3 rounded-xl border ${border} text-xs font-mono shadow-xl transition-all duration-300 opacity-0 translate-y-2 pointer-events-auto max-w-sm flex items-center justify-between gap-3`;
    toast.innerHTML = `
      <span>${escapeHtml(msg)}</span>
      <button onclick="this.parentElement.remove()" class="text-zinc-500 hover:text-white">&times;</button>
    `;

    container.appendChild(toast);
    requestAnimationFrame(() => {
      toast.classList.remove('opacity-0', 'translate-y-2');
    });

    setTimeout(() => {
      toast.classList.add('opacity-0', '-translate-y-2');
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }
};

document.addEventListener('DOMContentLoaded', () => App.init());
