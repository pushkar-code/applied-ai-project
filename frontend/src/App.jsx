import { useCallback, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  askQuestion,
  createConversation,
  deleteDocument,
  deleteConversation,
  getConversation,
  getConversations,
  getDocuments,
  uploadDocument,
  updateConversation,
} from './services/api'
import './App.css'

const suggestions = [
  {
    label: 'Summarize a paper',
    question: 'What are the main contributions of this paper?',
    icon: 'sparkles',
  },
  {
    label: 'Explore methodology',
    question: 'What methods and datasets were used?',
    icon: 'layers',
  },
  {
    label: 'Find key results',
    question: 'What were the most important findings?',
    icon: 'chart',
  },
]

const MAX_CONVERSATION_TITLE_LENGTH = 60

function conversationTitleFromQuestion(question) {
  const normalized = question.trim().replace(/\s+/g, ' ')
  if (normalized.length <= MAX_CONVERSATION_TITLE_LENGTH) return normalized

  const titleLimit = MAX_CONVERSATION_TITLE_LENGTH - 1
  const shortened = normalized.slice(0, titleLimit)
  const lastSpace = shortened.lastIndexOf(' ')
  const cleanTitle = lastSpace > 0 ? shortened.slice(0, lastSpace) : shortened.trimEnd()
  return `${cleanTitle}…`
}

function replaceTableCellBreakTags(nodes) {
  return nodes.flatMap((node) => {
    if (node.type === 'html' && /^<br\s*\/?>$/i.test(node.value.trim())) {
      return [{ type: 'break' }]
    }

    if (node.type === 'text' && /<br\s*\/?>/i.test(node.value)) {
      return node.value
        .split(/(<br\s*\/?>)/gi)
        .filter(Boolean)
        .map((part) => (
          /^<br\s*\/?>$/i.test(part)
            ? { type: 'break' }
            : { type: 'text', value: part }
        ))
    }

    if (node.children) {
      return [{ ...node, children: replaceTableCellBreakTags(node.children) }]
    }

    return [node]
  })
}

function remarkTableCellBreaks() {
  return (tree) => {
    function visit(node) {
      if (node.type === 'tableCell') {
        node.children = replaceTableCellBreakTags(node.children)
        return
      }
      node.children?.forEach(visit)
    }

    visit(tree)
  }
}

function Icon({ name, size = 18 }) {
  const common = {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.7,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    'aria-hidden': true,
  }

  const shapes = {
    book: <><path d="M12 7v14" /><path d="M3 18V5a2 2 0 0 1 2-2h3a4 4 0 0 1 4 4 4 4 0 0 1 4-4h3a2 2 0 0 1 2 2v13a2 2 0 0 1-2 2h-4a3 3 0 0 0-3 2 3 3 0 0 0-3-2H5a2 2 0 0 1-2-2Z" /></>,
    plus: <><path d="M12 5v14" /><path d="M5 12h14" /></>,
    upload: <><path d="M12 16V4" /><path d="m7 9 5-5 5 5" /><path d="M5 15v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4" /></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" /><path d="M14 2v6h6M8 13h8M8 17h8" /></>,
    settings: <><path d="M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z" /><path d="m19.4 15 .1.1 1.1.9-1 1.8-1.4-.5a8 8 0 0 1-1.6.9l-.3 1.5h-2.1l-.4-1.4a8 8 0 0 1-1.8 0l-.8 1.2-1.9-.8.3-1.5a8 8 0 0 1-1.2-1.3l-1.5.1-.7-2 1.3-.8a8 8 0 0 1-.1-1.8l-1.3-.8.7-2 1.5.1a8 8 0 0 1 1.2-1.3l-.3-1.5 1.9-.8.8 1.2a8 8 0 0 1 1.8 0l.4-1.4h2.1l.3 1.5a8 8 0 0 1 1.6.9l1.4-.5 1 1.8-1.1.9a8 8 0 0 1 0 1.8l1.2.8-.8 2-1.5-.1Z" transform="translate(-2 -2) scale(1.16)" /></>,
    sparkles: <><path d="m12 3 1.5 5.5L19 10l-5.5 1.5L12 17l-1.5-5.5L5 10l5.5-1.5L12 3Z" /><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15ZM5 2l.7 1.8L7.5 4.5l-1.8.7L5 7l-.7-1.8-1.8-.7 1.8-.7L5 2Z" /></>,
    layers: <><path d="m12 3 9 5-9 5-9-5 9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></>,
    chart: <><path d="M4 19V5M4 19h17" /><path d="m7 15 4-4 3 2 6-7" /><path d="M16 6h4v4" /></>,
    send: <><path d="m21 3-7.5 18-3.5-7-7-3.5L21 3Z" /><path d="M10 14 21 3" /></>,
    trash: <><path d="M3 6h18" /><path d="M8 6V4h8v2M19 6l-1 14H6L5 6" /><path d="M10 11v5M14 11v5" /></>,
  }

  return <svg {...common}>{shapes[name]}</svg>
}

function Sidebar({
  conversations,
  conversationsLoading,
  conversationsError,
  activeConversationId,
  onSelectConversation,
  onNewChat,
  onRenameConversation,
  onDeleteConversation,
  isAsking,
  documents,
  onDocumentsChange,
  selectedDocumentIds,
  onToggleDocument,
  onSelectionChange,
  onDocumentDeleted,
  selectionDisabled,
}) {
  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState('')
  const [isUploading, setIsUploading] = useState(false)
  const [uploadFeedback, setUploadFeedback] = useState(null)
  const [deleteFeedback, setDeleteFeedback] = useState(null)
  const [deletingDocumentId, setDeletingDocumentId] = useState(null)
  const [refreshVersion, setRefreshVersion] = useState(0)
  const [editingConversationId, setEditingConversationId] = useState(null)
  const [conversationTitleDraft, setConversationTitleDraft] = useState('')
  const [conversationActionError, setConversationActionError] = useState('')
  const fileInputRef = useRef(null)

  function startConversationRename(conversation) {
    setEditingConversationId(conversation.id)
    setConversationTitleDraft(conversation.title)
    setConversationActionError('')
  }

  async function saveConversationRename(event, conversationId) {
    event.preventDefault()
    const title = conversationTitleDraft.trim()
    if (!title) {
      setConversationActionError('A conversation title cannot be empty.')
      return
    }

    try {
      await onRenameConversation(conversationId, title)
      setEditingConversationId(null)
      setConversationActionError('')
    } catch (error) {
      setConversationActionError(error.message || 'Could not rename this conversation.')
    }
  }

  async function confirmDeleteConversation(conversation) {
    const confirmed = window.confirm(`Delete “${conversation.title}”? This cannot be undone.`)
    if (!confirmed) return

    setConversationActionError('')
    try {
      await onDeleteConversation(conversation.id)
      if (editingConversationId === conversation.id) setEditingConversationId(null)
    } catch (error) {
      setConversationActionError(error.message || 'Could not delete this conversation.')
    }
  }

  useEffect(() => {
    let isCurrent = true

    async function loadDocuments() {
      try {
        const data = await getDocuments()
        if (isCurrent) onDocumentsChange(data.documents)
      } catch (loadError) {
        if (isCurrent) setError(loadError.message || 'Could not load documents.')
      } finally {
        if (isCurrent) setIsLoading(false)
      }
    }

    loadDocuments()
    return () => {
      isCurrent = false
    }
  }, [refreshVersion, onDocumentsChange])

  function openFilePicker() {
    if (!isUploading && !deletingDocumentId) fileInputRef.current?.click()
  }

  async function handleFileSelection(event) {
    const file = event.currentTarget.files?.[0]
    event.currentTarget.value = ''
    if (!file || isUploading || deletingDocumentId) return

    const isPdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf')
    if (!isPdf) {
      setUploadFeedback({ type: 'error', text: 'Choose a PDF file to upload.' })
      return
    }

    setIsUploading(true)
    setUploadFeedback({ type: 'loading', text: `Uploading ${file.name}…` })
    try {
      const result = await uploadDocument(file)
      const statusText = result.already_indexed
        ? 'This document was already indexed.'
        : 'Your document was uploaded and indexed.'
      setUploadFeedback({ type: 'success', text: `${file.name}: ${statusText}` })
      setError('')
      setIsLoading(true)
      setRefreshVersion((version) => version + 1)
    } catch (uploadError) {
      setUploadFeedback({
        type: 'error',
        text: uploadError.message || 'The PDF could not be uploaded.',
      })
    } finally {
      setIsUploading(false)
    }
  }

  async function handleDeleteDocument(document) {
    if (deletingDocumentId || isUploading || selectionDisabled) return
    const confirmed = window.confirm(
      `Delete “${document.filename}”? This will remove its indexed chunks.`,
    )
    if (!confirmed) return

    setDeletingDocumentId(document.document_id)
    setDeleteFeedback({ type: 'loading', text: `Deleting ${document.filename}…` })
    try {
      const result = await deleteDocument(document.document_id)
      setDeleteFeedback({
        type: 'success',
        text: `${document.filename} deleted (${result.deleted_chunks} chunks).`,
      })
      onDocumentDeleted(document.document_id)
      setError('')
      setIsLoading(true)
      setRefreshVersion((version) => version + 1)
    } catch (deleteError) {
      setDeleteFeedback({
        type: 'error',
        text: deleteError.message || `Could not delete ${document.filename}.`,
      })
    } finally {
      setDeletingDocumentId(null)
    }
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-top">
        <a className="brand" href="#home" aria-label="Research Assistant home">
          <span className="brand-mark"><Icon name="book" size={19} /></span>
          <span>Research Assistant</span>
        </a>
        <button className="new-chat-button" type="button" onClick={onNewChat} disabled={isAsking}>
          <Icon name="plus" size={17} />
          <span>New chat</span>
          <span className="shortcut">⌘ K</span>
        </button>
      </div>

      <section className="previous-chats" aria-labelledby="previous-chats-title">
        <div className="section-heading">
          <h2 id="previous-chats-title">Previous chats</h2>
        </div>
        <div className="conversation-list" aria-live="polite">
          {conversationsLoading && conversations.length === 0 && (
            <p className="document-state">Loading chats…</p>
          )}
          {conversationsError && (
            <p className="document-state is-error">{conversationsError}</p>
          )}
          {conversationActionError && (
            <p className="document-state is-error" role="alert">{conversationActionError}</p>
          )}
          {!conversationsLoading && !conversationsError && conversations.length === 0 && (
            <p className="document-state">No previous chats.</p>
          )}
          {conversations.map((conversation) => (
            <div className="conversation-row" key={conversation.id}>
              {editingConversationId === conversation.id ? (
                <form
                  className="conversation-rename-form"
                  onSubmit={(event) => saveConversationRename(event, conversation.id)}
                >
                  <input
                    aria-label="Conversation title"
                    value={conversationTitleDraft}
                    maxLength={255}
                    onChange={(event) => setConversationTitleDraft(event.target.value)}
                    autoFocus
                  />
                  <button type="submit" disabled={isAsking}>Save</button>
                  <button
                    type="button"
                    onClick={() => setEditingConversationId(null)}
                    disabled={isAsking}
                  >
                    Cancel
                  </button>
                </form>
              ) : (
                <>
                  <button
                    className={`conversation-item${activeConversationId === conversation.id ? ' is-active' : ''}`}
                    type="button"
                    onClick={() => onSelectConversation(conversation.id)}
                    disabled={isAsking}
                    aria-current={activeConversationId === conversation.id ? 'page' : undefined}
                    title={conversation.title}
                  >
                    {conversation.title}
                  </button>
                  <button
                    className="conversation-action"
                    type="button"
                    onClick={() => startConversationRename(conversation)}
                    disabled={isAsking}
                    aria-label={`Rename ${conversation.title}`}
                  >
                    Rename
                  </button>
                  <button
                    className="conversation-action is-delete"
                    type="button"
                    onClick={() => confirmDeleteConversation(conversation)}
                    disabled={isAsking}
                    aria-label={`Delete ${conversation.title}`}
                  >
                    Delete
                  </button>
                </>
              )}
            </div>
          ))}
        </div>
      </section>

      <section className="documents-section" aria-labelledby="documents-title">
        <input
          ref={fileInputRef}
          className="file-input"
          type="file"
          accept="application/pdf,.pdf"
          onChange={handleFileSelection}
          disabled={isUploading || Boolean(deletingDocumentId)}
          tabIndex={-1}
          aria-hidden="true"
        />
        <div className="section-heading">
          <h2 id="documents-title">Your documents</h2>
          <button
            className="icon-button upload-button"
            type="button"
            aria-label="Upload PDF"
            onClick={openFilePicker}
            disabled={isUploading || Boolean(deletingDocumentId)}
          >
            <Icon name="upload" size={17} />
          </button>
        </div>
        <div className="selection-controls">
          <span className="selection-count">{selectedDocumentIds.length} selected</span>
          <button
            className="selection-toggle"
            type="button"
            disabled={documents.length === 0 || selectionDisabled || Boolean(deletingDocumentId)}
            onClick={() => {
              const allSelected = documents.length > 0
                && documents.every((document) => selectedDocumentIds.includes(document.document_id))
              onSelectionChange(allSelected ? [] : documents.map((document) => document.document_id))
            }}
          >
            {documents.length > 0 && documents.every((document) => selectedDocumentIds.includes(document.document_id))
              ? 'Clear selection'
              : 'Select all'}
          </button>
        </div>
        <button
          className="upload-link"
          type="button"
          onClick={openFilePicker}
          disabled={isUploading || Boolean(deletingDocumentId)}
        >
          <Icon name="upload" size={16} />
          <span>{isUploading ? 'Uploading PDF…' : 'Upload PDF'}</span>
        </button>
        {uploadFeedback && (
          <p className={`upload-feedback is-${uploadFeedback.type}`} role={uploadFeedback.type === 'error' ? 'alert' : 'status'}>
            {uploadFeedback.text}
          </p>
        )}
        {deleteFeedback && (
          <p className={`upload-feedback is-${deleteFeedback.type}`} role={deleteFeedback.type === 'error' ? 'alert' : 'status'}>
            {deleteFeedback.text}
          </p>
        )}
        <div className="document-list" aria-live="polite">
          {isLoading && <p className="document-state">Loading documents…</p>}
          {!isLoading && error && <p className="document-state is-error">{error}</p>}
          {!isLoading && !error && documents.length === 0 && (
            <p className="document-state">No documents yet. Upload a PDF to get started.</p>
          )}
          {!isLoading && !error && documents.map((document) => (
            <div
              className={`document-item${selectedDocumentIds.includes(document.document_id) ? ' is-active' : ''}${deletingDocumentId === document.document_id ? ' is-deleting' : ''}`}
              key={document.document_id}
            >
              <label className="document-select-label">
                <input
                  type="checkbox"
                  checked={selectedDocumentIds.includes(document.document_id)}
                  disabled={selectionDisabled || Boolean(deletingDocumentId)}
                  onChange={() => onToggleDocument(document.document_id)}
                  aria-label={`Select ${document.filename}`}
                />
                <Icon name="file" size={17} />
                <span className="document-copy">
                  <span className="document-title" title={document.filename}>{document.filename}</span>
                  <span className="document-meta">
                    {deletingDocumentId === document.document_id
                      ? 'Deleting…'
                      : `${document.indexed_chunk_count} indexed chunks`}
                  </span>
                </span>
              </label>
              <button
                className="delete-document-button"
                type="button"
                aria-label={`Delete ${document.filename}`}
                title={`Delete ${document.filename}`}
                disabled={Boolean(deletingDocumentId) || isUploading || selectionDisabled}
                onClick={() => handleDeleteDocument(document)}
              >
                {deletingDocumentId === document.document_id
                  ? <span className="delete-spinner" aria-hidden="true" />
                  : <Icon name="trash" size={16} />}
              </button>
            </div>
          ))}
        </div>
      </section>

      <button className="settings-button" type="button">
        <Icon name="settings" size={18} />
        <span>Settings</span>
      </button>
    </aside>
  )
}

function WelcomePanel() {
  return (
    <section className="welcome-panel" aria-labelledby="welcome-title">
      <div className="welcome-icon"><Icon name="sparkles" size={23} /></div>
      <p className="eyebrow">YOUR RESEARCH, IN FOCUS</p>
      <h1 id="welcome-title">What are you working on?</h1>
      <p className="welcome-copy">
        Ask questions about your papers, explore new ideas, and find the insights that matter.
      </p>

      <div className="suggestion-grid">
        {suggestions.map((suggestion) => (
          <article className="suggestion-card" key={suggestion.label}>
            <span className="suggestion-icon"><Icon name={suggestion.icon} size={18} /></span>
            <span className="suggestion-label">{suggestion.label}</span>
            <span className="suggestion-question">{suggestion.question}</span>
            <span className="suggestion-arrow" aria-hidden="true">↗</span>
          </article>
        ))}
      </div>
    </section>
  )
}

function ChatConversation({ messages, isAsking }) {
  return (
    <div className="conversation" aria-live="polite">
      {messages.map((message, index) => (
        <article className={`chat-message ${message.role}`} key={`${message.role}-${index}`}>
          {message.role === 'user' ? (
            <div className="user-message-bubble">{message.content}</div>
          ) : (
            <div className="assistant-message-content">
              <div className="assistant-message-header">
                <span className="assistant-avatar"><Icon name="sparkles" size={15} /></span>
                <span>Research Assistant</span>
                {message.provider && <span className="answer-provider">{message.provider}{message.model ? ` · ${message.model}` : ''}</span>}
              </div>
              <div className="assistant-markdown">
                <ReactMarkdown
                  remarkPlugins={[remarkGfm, remarkTableCellBreaks]}
                  components={{
                    table: ({ children }) => (
                      <div className="markdown-table-wrap"><table>{children}</table></div>
                    ),
                  }}
                >
                  {message.content}
                </ReactMarkdown>
              </div>
              {message.sources?.length > 0 && (
                <section className="answer-sources" aria-label="Answer sources">
                  <h3>Sources</h3>
                  <div className="source-list">
                    {message.sources.map((source) => (
                      <article className="source-card" key={source.chunk_id}>
                        <div className="source-heading">
                          <span>Page {source.page_number}</span>
                          {source.section_name && <span>{source.section_name}</span>}
                        </div>
                        <p>{source.excerpt}</p>
                      </article>
                    ))}
                  </div>
                </section>
              )}
            </div>
          )}
        </article>
      ))}
      {isAsking && (
        <div className="answer-loading" role="status">
          <span className="loading-dots"><i /><i /><i /></span>
          <span>Reviewing your document…</span>
        </div>
      )}
    </div>
  )
}

function MessageComposer({
  question,
  onQuestionChange,
  onSubmit,
  isAsking,
  error,
  hasSelectedDocument,
}) {
  return (
    <div className="composer-wrap">
      {error && <p className="chat-error" role="alert">{error}</p>}
      <form className="composer" onSubmit={onSubmit}>
        <textarea
          aria-label="Message"
          placeholder={hasSelectedDocument ? 'Ask anything about this paper…' : 'Select a document, then ask a question…'}
          rows="1"
          value={question}
          onChange={(event) => onQuestionChange(event.target.value)}
          disabled={isAsking}
        />
        <button className="send-button" type="submit" aria-label="Send message" disabled={isAsking}>
          <Icon name="send" size={18} />
        </button>
      </form>
      <p className="composer-note">Answers are grounded in your documents and include source pages.</p>
    </div>
  )
}

function App() {
  const [documents, setDocuments] = useState([])
  const [conversations, setConversations] = useState([])
  const [conversationsLoading, setConversationsLoading] = useState(true)
  const [conversationsError, setConversationsError] = useState('')
  const [selectedDocumentIds, setSelectedDocumentIds] = useState([])
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(null)
  const [isAsking, setIsAsking] = useState(false)
  const [isLoadingConversation, setIsLoadingConversation] = useState(false)
  const [chatError, setChatError] = useState('')
  const isSubmittingRef = useRef(false)
  const conversationLoadIdRef = useRef(0)
  const conversationListRequestIdRef = useRef(0)
  const initialConversationLoadRef = useRef(false)
  const manuallyRenamedConversationIdsRef = useRef(new Set())
  const autoTitleRequestsRef = useRef(new Map())

  const refreshConversations = useCallback(async () => {
    const requestId = ++conversationListRequestIdRef.current
    setConversationsLoading(true)
    try {
      const result = await getConversations()
      if (requestId !== conversationListRequestIdRef.current) return
      setConversations(Array.isArray(result.conversations) ? result.conversations : [])
      setConversationsError('')
    } catch (error) {
      if (requestId === conversationListRequestIdRef.current) {
        setConversationsError(error.message || 'Could not load previous chats.')
      }
    } finally {
      if (requestId === conversationListRequestIdRef.current) {
        setConversationsLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    if (initialConversationLoadRef.current) return
    initialConversationLoadRef.current = true
    refreshConversations()
  }, [refreshConversations])

  function updateConversationTitleInList(conversationId, title) {
    setConversations((current) => current.map((conversation) => (
      conversation.id === conversationId ? { ...conversation, title } : conversation
    )))
  }

  function persistAutomaticTitle(conversationId, questionText) {
    const title = conversationTitleFromQuestion(questionText)
    const titleRequest = updateConversation(conversationId, { title })
      .then(() => {
        if (!manuallyRenamedConversationIdsRef.current.has(conversationId)) {
          updateConversationTitleInList(conversationId, title)
        }
      })
      .catch((error) => {
        setConversationsError(error.message || 'Could not update the conversation title.')
      })
      .finally(() => {
        if (autoTitleRequestsRef.current.get(conversationId) === titleRequest) {
          autoTitleRequestsRef.current.delete(conversationId)
        }
        if (!manuallyRenamedConversationIdsRef.current.has(conversationId)) {
          refreshConversations()
        }
      })
    autoTitleRequestsRef.current.set(conversationId, titleRequest)
  }

  async function handleRenameConversation(conversationId, title) {
    manuallyRenamedConversationIdsRef.current.add(conversationId)
    const pendingAutoTitle = autoTitleRequestsRef.current.get(conversationId)
    if (pendingAutoTitle) await pendingAutoTitle

    await updateConversation(conversationId, { title })
    updateConversationTitleInList(conversationId, title)
    await refreshConversations()
  }

  async function handleDeleteConversation(conversationId) {
    const pendingAutoTitle = autoTitleRequestsRef.current.get(conversationId)
    if (pendingAutoTitle) await pendingAutoTitle
    await deleteConversation(conversationId)

    conversationListRequestIdRef.current += 1
    setConversationsLoading(false)
    setConversations((current) => current.filter(
      (conversation) => conversation.id !== conversationId,
    ))
    manuallyRenamedConversationIdsRef.current.delete(conversationId)
    if (activeConversationId === conversationId) {
      conversationLoadIdRef.current += 1
      setIsLoadingConversation(false)
      setActiveConversationId(null)
      setMessages([])
      setQuestion('')
      setChatError('')
    }
  }

  function handleSelectionChange(nextDocumentIds) {
    const uniqueIds = [...new Set(nextDocumentIds)]
    const selectionUnchanged = uniqueIds.length === selectedDocumentIds.length
      && uniqueIds.every((id) => selectedDocumentIds.includes(id))
    if (selectionUnchanged) return

    setSelectedDocumentIds(uniqueIds)
    setQuestion('')
    setMessages([])
    setActiveConversationId(null)
    conversationLoadIdRef.current += 1
    setChatError('')
  }

  async function handleSelectConversation(conversationId) {
    const requestId = ++conversationLoadIdRef.current
    setIsLoadingConversation(true)
    setChatError('')
    try {
      const conversation = await getConversation(conversationId)
      if (requestId !== conversationLoadIdRef.current) return

      setActiveConversationId(conversation.id)
      setSelectedDocumentIds(conversation.selected_document_ids || [])
      setMessages(
        [...(conversation.messages || [])]
          .sort((left, right) => (
            new Date(left.created_at).getTime() - new Date(right.created_at).getTime()
          ))
          .map((message) => ({
            role: message.role,
            content: message.content,
            provider: message.provider,
            model: message.model,
            sources: Array.isArray(message.sources) ? message.sources : [],
          })),
      )
      setQuestion('')
    } catch (error) {
      if (requestId === conversationLoadIdRef.current) {
        setChatError(error.message || 'Could not load this conversation.')
      }
    } finally {
      if (requestId === conversationLoadIdRef.current) setIsLoadingConversation(false)
    }
  }

  function handleNewChat() {
    conversationLoadIdRef.current += 1
    setIsLoadingConversation(false)
    setMessages([])
    setQuestion('')
    setActiveConversationId(null)
    setChatError('')
  }

  function handleToggleDocument(documentId) {
    const nextIds = selectedDocumentIds.includes(documentId)
      ? selectedDocumentIds.filter((id) => id !== documentId)
      : [...selectedDocumentIds, documentId]
    handleSelectionChange(nextIds)
  }

  function handleDocumentDeleted(documentId) {
    handleSelectionChange(selectedDocumentIds.filter((id) => id !== documentId))
  }

  async function handleQuestionSubmit(event) {
    event.preventDefault()
    if (isAsking || isLoadingConversation || isSubmittingRef.current) return

    const trimmedQuestion = question.trim()
    if (selectedDocumentIds.length === 0) {
      setChatError('Select at least one document from the sidebar before asking a question.')
      return
    }
    if (!trimmedQuestion) {
      setChatError('Enter a question before sending.')
      return
    }

    setChatError('')
    setQuestion('')
    setMessages((current) => [...current, { role: 'user', content: trimmedQuestion }])
    isSubmittingRef.current = true
    setIsAsking(true)
    try {
      let conversationId = activeConversationId
      let createdConversation = false
      if (!conversationId) {
        const conversation = await createConversation(selectedDocumentIds)
        conversationId = conversation?.id
        if (!conversationId) {
          throw new Error('The conversation could not be created.')
        }
        setActiveConversationId(conversationId)
        createdConversation = true
      }

      const existingConversation = conversations.find(
        (conversation) => conversation.id === conversationId,
      )
      const isFirstMessage = createdConversation
        || (messages.length === 0 && existingConversation?.title === 'New conversation')
      if (isFirstMessage) persistAutomaticTitle(conversationId, trimmedQuestion)

      const result = await askQuestion(
        trimmedQuestion,
        selectedDocumentIds,
        conversationId,
      )
      setMessages((current) => [
        ...current,
        {
          role: 'assistant',
          content: result.answer,
          provider: result.provider,
          model: result.model,
          sources: Array.isArray(result.sources) ? result.sources : [],
        },
      ])
    } catch (error) {
      setChatError(error.message || 'The question could not be answered. Please try again.')
      setQuestion(trimmedQuestion)
    } finally {
      isSubmittingRef.current = false
      setIsAsking(false)
    }
  }

  const selectedFilenames = documents
    .filter((document) => selectedDocumentIds.includes(document.document_id))
    .map((document) => document.filename)
  const selectionLabel = selectedFilenames.length > 0 ? selectedFilenames.join(', ') : 'All documents'

  return (
    <div className="app-shell">
      <Sidebar
        conversations={conversations}
        conversationsLoading={conversationsLoading}
        conversationsError={conversationsError}
        activeConversationId={activeConversationId}
        onSelectConversation={handleSelectConversation}
        onNewChat={handleNewChat}
        onRenameConversation={handleRenameConversation}
        onDeleteConversation={handleDeleteConversation}
        isAsking={isAsking}
        documents={documents}
        onDocumentsChange={setDocuments}
        selectedDocumentIds={selectedDocumentIds}
        onToggleDocument={handleToggleDocument}
        onSelectionChange={handleSelectionChange}
        onDocumentDeleted={handleDocumentDeleted}
        selectionDisabled={isAsking || isLoadingConversation}
      />
      <main className="main-panel">
        <header className="main-header">
          <div className="mobile-brand">
            <span className="brand-mark"><Icon name="book" size={18} /></span>
            <span>Research Assistant</span>
          </div>
          <div className="mobile-scope" title={selectionLabel}>
            {selectionLabel}
          </div>
          <div className="header-title">
            <span>Research Assistant</span>
            <span className="header-scope" title={selectionLabel}>
              {selectionLabel}
            </span>
          </div>
          <div className="header-status"><span className="status-dot" />Ready to explore</div>
        </header>
        <div className={`chat-content${messages.length ? ' has-messages' : ''}`}>
          {messages.length === 0 ? (
            <WelcomePanel />
          ) : (
            <ChatConversation messages={messages} isAsking={isAsking} />
          )}
          <MessageComposer
            question={question}
            onQuestionChange={setQuestion}
            onSubmit={handleQuestionSubmit}
            isAsking={isAsking || isLoadingConversation}
            error={chatError}
            hasSelectedDocument={selectedDocumentIds.length > 0}
          />
        </div>
      </main>
    </div>
  )
}

export default App
